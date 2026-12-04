"""Local V3 web app: multi-track automatic mutation design + optional real ESM-2."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer
from urllib.parse import parse_qs, urlparse

from enzyme_lab.design import (
    DEFAULT_MAX_SEQUENCE_LENGTH, generate_double_mutants, generate_single_mutants,
    parse_fasta_or_sequence, parse_protected_positions,
)
from enzyme_lab.esm2 import ESM2Config, ESM2Scorer, ESM2Unavailable
from enzyme_lab.ranking import rank_candidates
from enzyme_lab.tracks import get_track, list_tracks

ROOT = Path(__file__).resolve().parent
ACTIVITY_DIR = ROOT / "models" / "activity_heads"
MAX_REQUEST_BYTES = 3 * 1024 * 1024


class DesignService:
    def __init__(self):
        self.scorers = {}
        self.exports = {}

    def available_activity_heads(self):
        heads = []
        for path in sorted(ACTIVITY_DIR.glob("*.pt")):
            metadata_path = path.with_suffix(".metrics.json")
            if not metadata_path.exists():
                continue
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            heads.append({
                "file": path.name, "track": metadata.get("track"),
                "target_name": metadata.get("target_name"), "target_unit": metadata.get("target_unit"),
                "target_direction": metadata.get("target_direction", "higher_better"),
                "model_name": metadata.get("model_name"),
            })
        return heads

    def _select_activity_head(self, track_id, selected_file=None):
        matching = [head for head in self.available_activity_heads() if head["track"] == track_id]
        if selected_file:
            selected_file = Path(str(selected_file)).name
            match = next((head for head in matching if head["file"] == selected_file), None)
            if match is None:
                raise ValueError("所选活性头不存在或不属于当前赛道")
            return ACTIVITY_DIR / match["file"], match
        if len(matching) == 1:
            return ACTIVITY_DIR / matching[0]["file"], matching[0]
        return None, None

    def status(self):
        heads = self.available_activity_heads()
        return {
            "version": "3.0.0",
            "tracks": list_tracks(),
            "transformers_installed": importlib.util.find_spec("transformers") is not None,
            "esm2_weights_loaded": bool(self.scorers),
            "max_sequence_length": DEFAULT_MAX_SEQUENCE_LENGTH,
            "default_model": "facebook/esm2_t6_8M_UR50D",
            "activity_heads": heads,
            "activity_head_note": "只有使用真实实验标签训练并有 metrics 元数据的赛道头才可用于活性预测。",
        }

    def _get_scorer(self, model_name, window_size, overlap, batch_size, local_files_only):
        key = (model_name, int(window_size), int(overlap), int(batch_size), bool(local_files_only))
        if key not in self.scorers:
            self.scorers[key] = ESM2Scorer(ESM2Config(
                model_name=model_name, window_size=int(window_size), overlap=int(overlap),
                batch_size=int(batch_size), local_files_only=bool(local_files_only),
            ))
        return self.scorers[key]

    def design(self, request):
        if not isinstance(request, dict):
            raise ValueError("请求格式必须是 JSON 对象")
        track_id = request.get("track", "custom")
        track = get_track(track_id, request.get("custom_track_label"))
        sequence = parse_fasta_or_sequence(request.get("sequence", ""))
        protected = parse_protected_positions(request.get("protected_positions", ""), len(sequence))
        max_candidates = min(max(int(request.get("max_candidates", 2000)), 1), 5000)
        single, single_meta = generate_single_mutants(
            sequence, protected_positions=protected, max_candidates=max_candidates,
            seed=int(request.get("seed", 42)),
        )
        candidates = [item.to_dict() | {"candidate_type": "single"} for item in single]
        double_meta = None
        if request.get("include_double", False):
            max_double = min(max(int(request.get("max_double_candidates", 500)), 1), 1000)
            max_sites = min(max(int(request.get("double_site_limit", 20)), 2), 100)
            double, double_meta = generate_double_mutants(
                sequence, protected_positions=protected, max_candidates=max_double,
                max_sites=max_sites, seed=int(request.get("seed", 42)) + 1,
            )
            candidates.extend(item.to_dict() | {"candidate_type": "double"} for item in double)

        warnings = [
            "当前只生成等长氨基酸替换，不包含插入、缺失、非天然氨基酸或蛋白复合体共进化设计。",
            "未提供结构/功能注释时，系统不会自动猜测催化残基；请将已知必需位点填入保护位点。",
            "ESM-2 分数表示序列模型兼容性，不等于酶活性、催化效率或实验成功概率。",
        ]
        model_name = request.get("model_name") or "facebook/esm2_t6_8M_UR50D"
        use_esm = bool(request.get("use_esm2", False))
        scorer = None
        if use_esm:
            try:
                scorer = self._get_scorer(
                    model_name, request.get("window_size", 900), request.get("overlap", 128),
                    request.get("batch_size", 2), request.get("local_files_only", False),
                )
                score_rows = scorer.score_variants(sequence, [item["sequence"] for item in candidates])
                for item, score in zip(candidates, score_rows):
                    item.update(score)
            except ESM2Unavailable:
                raise
            except Exception as error:
                raise ValueError(f"ESM-2 评分失败：{error}") from error
        else:
            warnings.append("本次未启用 ESM-2；候选只完成生成和突变注释，未进行模型评分或生物学排序。")

        esm_weight = max(0.0, float(request.get("esm_weight", 1.0)))
        activity_weight = max(0.0, float(request.get("activity_weight", 1.0)))
        activity_head_path, activity_head_metadata = self._select_activity_head(track_id, request.get("activity_head"))
        activity_refined = False
        activity_refined_count = 0
        if scorer:
            esm_screened = rank_candidates(candidates, {"esm2_delta_log_likelihood": 1.0})
            for index, item in enumerate(esm_screened, 1):
                item["esm_screen_rank"] = index
                item["ranking_stage"] = "esm_screen_only"
            if activity_head_path is not None and activity_head_path.exists():
                try:
                    from enzyme_lab.activity import ActivityPredictor
                    shortlist = esm_screened[:min(128, len(esm_screened))]
                    predictor = ActivityPredictor(str(activity_head_path), scorer)
                    all_predictions = predictor.predict(sequence, [sequence] + [item["sequence"] for item in shortlist])
                    wt_prediction, predictions = all_predictions[0], all_predictions[1:]
                    direction = predictor.metadata.get("target_direction", "higher_better")
                    for item, prediction in zip(shortlist, predictions):
                        item["activity_prediction"] = prediction
                        item["activity_delta"] = prediction - wt_prediction
                        item["activity_rank_value"] = item["activity_delta"] if direction == "higher_better" else -item["activity_delta"]
                    refined = rank_candidates(shortlist, {
                        "esm2_delta_log_likelihood": esm_weight,
                        "activity_rank_value": activity_weight,
                    })
                    for index, item in enumerate(refined, 1):
                        item["rank"] = index if item.get("composite_rank_score") is not None else None
                        item["ranking_stage"] = "activity_refined"
                    remaining = esm_screened[len(shortlist):]
                    for index, item in enumerate(remaining, len(refined) + 1):
                        item["rank"] = index if esm_weight > 0 else None
                        item["composite_rank_score"] = None
                        item["rank_components"] = {}
                        item["ranking_stage"] = "esm_screen_only"
                    ranked = refined + remaining
                    activity_refined = True
                    activity_refined_count = len(shortlist)
                    if len(esm_screened) > len(shortlist):
                        warnings.append(f"采用两阶段筛选：ESM-2 对全部 {len(esm_screened)} 条候选初筛，真实实验活性头再精筛 ESM-2 Top {len(shortlist)}；其余候选保留 ESM-2 初筛顺序。")
                except Exception as error:
                    warnings.append(f"检测到实验活性头但加载/预测失败：{error}；本次只使用 ESM-2 排序。")
                    ranked = rank_candidates(candidates, {"esm2_delta_log_likelihood": esm_weight})
                    for index, item in enumerate(ranked, 1):
                        item["rank"] = index if item.get("composite_rank_score") is not None else None
                        item["esm_screen_rank"] = index
                        item["ranking_stage"] = "esm_screen_only"
            else:
                available_for_track = [head for head in self.available_activity_heads() if head["track"] == track_id]
                if len(available_for_track) > 1:
                    warnings.append("当前赛道有多个实验目标活性头；请选择要使用的 target head。本次只运行 ESM-2 初筛。")
                else:
                    warnings.append("当前赛道尚无真实实验训练的活性头；不输出酶活性预测。")
                ranked = rank_candidates(candidates, {"esm2_delta_log_likelihood": esm_weight})
                for index, item in enumerate(ranked, 1):
                    item["rank"] = index if item.get("composite_rank_score") is not None else None
                    item["esm_screen_rank"] = index
                    item["ranking_stage"] = "esm_screen_only"
        else:
            if request.get("activity_head"):
                warnings.append("使用实验活性头需要同时启用 ESM-2，以加载与训练时一致的序列表征模型。")
            ranked = rank_candidates(candidates, {"esm2_delta_log_likelihood": 0.0})
            for item in ranked:
                item["rank"] = None
                item["esm_screen_rank"] = None
                item["ranking_stage"] = "candidate_generation_only"

        weights = {"esm2_delta_log_likelihood": esm_weight,
                   "activity_rank_value": activity_weight if activity_refined else 0.0}
        design_id = uuid.uuid4().hex
        self.exports[design_id] = {
            "track": track_id, "sequence_length": len(sequence), "wild_type": sequence, "rows": ranked,
            "model_name": scorer.config.model_name if scorer else None,
        }
        while len(self.exports) > 2:
            self.exports.pop(next(iter(self.exports)))
        response_rows = []
        for item in ranked[:250]:
            response_rows.append({key: value for key, value in item.items() if key != "sequence"})
        return {
            "design_id": design_id,
            "track": track,
            "sequence_length": len(sequence),
            "single": single_meta,
            "double": double_meta,
            "candidate_count": len(ranked),
            "esm2_enabled": bool(scorer),
            "esm2_model": scorer.config.model_name if scorer else None,
            "esm2_window_residues": scorer.max_residues if scorer else None,
            "activity_head_used": activity_refined,
            "activity_refined_count": activity_refined_count,
            "activity_target": activity_head_metadata if activity_refined else None,
            "ranking_weights": weights,
            "score_semantics": "Δ masked-marginal log-likelihood（突变氨基酸相对 WT 氨基酸的条件 log 概率差；多点突变为逐位求和）" if scorer else None,
            "warnings": warnings,
            "results": response_rows,
            "results_truncated_for_browser": len(ranked) > len(response_rows),
        }

    def export_csv(self, design_id):
        if design_id not in self.exports:
            raise ValueError("设计结果已过期，请重新运行设计")
        payload = self.exports[design_id]
        stream = io.StringIO()
        fields = ["rank", "esm_screen_rank", "ranking_stage", "candidate_id", "candidate_type", "mutations", "mutation_count",
                  "positions_1based", "esm2_delta_log_likelihood", "esm2_mean_delta_per_mutation",
                  "activity_prediction", "activity_delta", "activity_rank_value", "composite_rank_score", "wild_type", "sequence"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in payload["rows"]:
            record = dict(row)
            record["wild_type"] = payload["wild_type"]
            record["positions_1based"] = ";".join(map(str, row.get("positions_1based", [])))
            writer.writerow(record)
        return stream.getvalue().encode("utf-8-sig")


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status=200, extra_headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value, status=200):
            self._send(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", status)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send((ROOT / "dashboard_v3.html").read_bytes(), "text/html; charset=utf-8")
            elif parsed.path == "/api/status":
                self._json(service.status())
            elif parsed.path == "/api/tracks":
                self._json(list_tracks())
            elif parsed.path == "/api/export.csv":
                design_id = parse_qs(parsed.query).get("id", [""])[0]
                try:
                    data = service.export_csv(design_id)
                    self._send(data, "text/csv; charset=utf-8", extra_headers={
                        "Content-Disposition": f'attachment; filename="EnzymeTransformer_V3_{design_id[:8]}.csv"'
                    })
                except ValueError as error:
                    self._json({"error": str(error)}, 404)
            else:
                self._json({"error": "Not found"}, 404)

        def do_POST(self):
            if self.path != "/api/design":
                self._json({"error": "Not found"}, 404)
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请求格式必须是 application/json")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    raise ValueError("请求体大小无效；最大 3 MB")
                request = json.loads(self.rfile.read(size))
                self._json(service.design(request))
            except ESM2Unavailable as error:
                self._json({"error": str(error)}, 503)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self._json({"error": str(error)}, 400)

        def log_message(self, fmt, *args):
            print("[web] " + fmt % args)

    return Handler


def main():
    import argparse
    parser = argparse.ArgumentParser(description="EnzymeTransformer V3 local web app")
    parser.add_argument("--host", default="127.0.0.1", help="默认仅监听本机，不暴露到局域网")
    parser.add_argument("--port", type=int, default=8503)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    service = DesignService()
    with ThreadingHTTPServer((args.host, args.port), make_handler(service)) as server:
        url = f"http://{args.host}:{server.server_port}/"
        print(f"EnzymeTransformer V3: {url}", flush=True)
        print("提示：首次启用 ESM-2 需要安装 requirements-esm.txt 并下载/加载真实预训练权重。", flush=True)
        if not args.no_browser:
            Timer(0.5, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n服务已停止。")


if __name__ == "__main__":
    main()
