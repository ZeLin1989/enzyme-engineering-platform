# References and model-weight notes

- Hugging Face ESM model documentation: https://huggingface.co/docs/transformers/model_doc/esm
- Default ESM-2 checkpoint: https://huggingface.co/facebook/esm2_t6_8M_UR50D
- ESM research code and model family: https://github.com/facebookresearch/esm
- PyTorch TransformerEncoder documentation: https://pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html

ESM-2 weights are not redistributed in this repository. The user downloads the selected checkpoint through Hugging Face or provides a local directory. Before publishing a model card, redistributing weights, or using a checkpoint commercially, review the exact license and usage terms attached to that specific checkpoint. Different checkpoints or downstream datasets may have different terms.

The V3 source code does not bundle protein sequences from external databases and does not include user experimental data. Users must verify that any sequence and assay data they upload are permitted for their intended use.
