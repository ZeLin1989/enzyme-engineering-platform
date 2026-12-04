"""Optional, real ESM-2 masked-marginal scoring and long-sequence embeddings.

ESM-2 scores describe sequence-model compatibility, not enzyme activity.
No random-weight or synthetic-score fallback is provided.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .design import AA, parse_fasta_or_sequence


@dataclass(frozen=True)
class ESM2Config:
    model_name: str = "facebook/esm2_t6_8M_UR50D"
    window_size: int = 900
    overlap: int = 128
    batch_size: int = 2
    local_files_only: bool = False
    device: str | None = None


class ESM2Unavailable(RuntimeError):
    pass


class ESM2Scorer:
    def __init__(self, config: ESM2Config | None = None):
        self.config = config or ESM2Config()
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as error:
            raise ESM2Unavailable(
                "缺少可选依赖 transformers。请在项目目录执行：python -m pip install -r requirements-esm.txt"
            ) from error
        self.device = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name, local_files_only=self.config.local_files_only
            )
            self.model = AutoModelForMaskedLM.from_pretrained(
                self.config.model_name, local_files_only=self.config.local_files_only
            )
        except Exception as error:
            raise ESM2Unavailable(
                f"无法加载 ESM-2 权重 {self.config.model_name!r}。请检查网络、模型 ID 或本地权重目录。原始错误：{error}"
            ) from error
        if not self.tokenizer.mask_token or self.tokenizer.mask_token_id is None:
            raise ESM2Unavailable("当前 tokenizer 没有 mask token，不能执行 masked-marginal 评分")
        self.mask_token = self.tokenizer.mask_token
        self.mask_token_id = int(self.tokenizer.mask_token_id)
        self.aa_order = AA
        self.aa_token_ids = {aa: int(self.tokenizer.convert_tokens_to_ids(aa)) for aa in self.aa_order}
        self.aa_vocab_indices = [self.aa_token_ids[aa] for aa in self.aa_order]
        if any(token_id == self.tokenizer.unk_token_id for token_id in self.aa_token_ids.values()):
            raise ESM2Unavailable("ESM-2 tokenizer 未能识别全部 20 种标准氨基酸")
        self.model.to(self.device).eval()
        model_limit = int(getattr(self.model.config, "max_position_embeddings", 1026)) - 2
        self.max_residues = min(int(self.config.window_size), model_limit)
        if self.max_residues < 16:
            raise ValueError("window_size 太小；至少需要 16 个氨基酸")
        if self.config.overlap < 0 or self.config.overlap >= self.max_residues:
            raise ValueError("overlap 必须大于等于 0 且小于窗口长度")
        self.hidden_size = int(getattr(self.model.config, "hidden_size"))

    @staticmethod
    def _validate_sequence(sequence: str):
        return parse_fasta_or_sequence(sequence)

    def _window_for_position(self, sequence: str, position: int):
        width = self.max_residues
        if len(sequence) <= width:
            start = 0
        else:
            start = max(0, min(position - width // 2, len(sequence) - width))
        end = min(len(sequence), start + width)
        return start, end

    def _masked_request(self, sequence: str, position: int):
        start, end = self._window_for_position(sequence, position)
        local_position = position - start
        residues = list(sequence[start:end])
        residues[local_position] = self.mask_token
        text = " ".join(residues)
        return (text, local_position), text, local_position

    @torch.inference_mode()
    def score_variants(self, wild_type: str, variants: list[str]):
        """Return Δ masked-marginal log-likelihood for each variant.

        At every changed site, the target residue is masked and the model compares
        log P(mutant residue | remaining local context) with log P(WT residue | context).
        Multi-mutant scores sum per-site effects; mean-per-mutation is also returned.
        """
        wild_type = self._validate_sequence(wild_type)
        requests = {}
        candidate_requests = []
        for variant in variants:
            variant = self._validate_sequence(variant)
            if len(variant) != len(wild_type):
                raise ValueError("ESM-2 变体必须与 WT 等长；当前版本只评分替换突变")
            positions = [i for i, (a, b) in enumerate(zip(wild_type, variant)) if a != b]
            if not positions:
                candidate_requests.append([])
                continue
            local = []
            for position in positions:
                key, masked_text, local_position = self._masked_request(variant, position)
                requests.setdefault(key, {"text": masked_text, "local_position": local_position})
                local.append((key, wild_type[position], variant[position]))
            candidate_requests.append(local)

        keys = list(requests)
        logits_by_key = {}
        for offset in range(0, len(keys), max(1, self.config.batch_size)):
            batch_keys = keys[offset:offset + max(1, self.config.batch_size)]
            features = [self.tokenizer(item["text"], add_special_tokens=True) for item in (requests[key] for key in batch_keys)]
            batch = self.tokenizer.pad(features, return_tensors="pt")
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            token_positions = torch.tensor([requests[key]["local_position"] + 1 for key in batch_keys],
                                           dtype=torch.long, device=self.device)  # ESM <cls> at index 0
            row_indices = torch.arange(len(batch_keys), dtype=torch.long, device=self.device)
            for row_index, key in enumerate(batch_keys):
                if int(input_ids[row_index, int(token_positions[row_index])]) != self.mask_token_id:
                    raise RuntimeError("ESM-2 mask token 位置与序列坐标不一致")
            if hasattr(self.model, "esm") and hasattr(self.model, "lm_head"):
                # Apply the LM head only at masked positions. This avoids materializing
                # [batch, sequence_length, vocabulary] logits for every residue.
                base_output = self.model.esm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                masked_hidden = base_output.last_hidden_state[row_indices, token_positions]
                masked_logits = self.model.lm_head(masked_hidden)
            else:
                output = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                masked_logits = output.logits[row_indices, token_positions]
            log_probs = torch.log_softmax(masked_logits.float(), dim=-1)
            aa_log_probs = log_probs[:, self.aa_vocab_indices].detach().cpu()
            for row_index, key in enumerate(batch_keys):
                logits_by_key[key] = aa_log_probs[row_index]

        results = []
        for local in candidate_requests:
            effects = []
            for key, wt_aa, alt_aa in local:
                log_probs = logits_by_key[key]
                effects.append(float(log_probs[self.aa_order.index(alt_aa)] - log_probs[self.aa_order.index(wt_aa)]))
            total = sum(effects)
            results.append({
                "esm2_delta_log_likelihood": total if effects else 0.0,
                "esm2_mean_delta_per_mutation": total / len(effects) if effects else 0.0,
                "esm2_mutation_count": len(effects),
            })
        return results

    def _window_ranges(self, length: int):
        width = self.max_residues
        if length <= width:
            return [(0, length, 0, length)]
        overlap = self.config.overlap
        stride = width - overlap
        starts = [0]
        while starts[-1] + width < length:
            next_start = starts[-1] + stride
            if next_start <= starts[-1]:
                break
            starts.append(next_start)
        ranges = []
        for index, start in enumerate(starts):
            end = min(length, start + width)
            keep_start = start if index == 0 else start + overlap // 2
            keep_end = end if index == len(starts) - 1 else end - (overlap - overlap // 2)
            if keep_end > keep_start:
                ranges.append((start, end, keep_start, keep_end))
        return ranges

    @torch.inference_mode()
    def embed_sequence(self, sequence: str):
        """Mean-pool last-layer residue embeddings over overlapping windows.

        Each residue contributes once (central-window pooling), avoiding double
        counting overlap regions. Returns a CPU float32 tensor of shape [hidden_size].
        """
        sequence = self._validate_sequence(sequence)
        pooled_sum = torch.zeros(self.hidden_size, dtype=torch.float32)
        covered = 0
        for start, end, keep_start, keep_end in self._window_ranges(len(sequence)):
            window = sequence[start:end]
            encoded = self.tokenizer(" ".join(window), return_tensors="pt", add_special_tokens=True)
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            if hasattr(self.model, "esm"):
                output = self.model.esm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                hidden_states = output.last_hidden_state
            else:
                output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                    output_hidden_states=True, return_dict=True)
                hidden_states = output.hidden_states[-1]
            hidden = hidden_states[0, 1:1 + len(window)].detach().float().cpu()
            local_start, local_end = keep_start - start, keep_end - start
            selected = hidden[local_start:local_end]
            pooled_sum += selected.sum(dim=0)
            covered += selected.shape[0]
        if covered != len(sequence):
            raise RuntimeError(f"长序列窗口覆盖异常：覆盖 {covered} / {len(sequence)}")
        return pooled_sum / covered
