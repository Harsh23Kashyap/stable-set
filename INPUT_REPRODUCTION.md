# Native input reproduction

The checked-in activation arrays are sufficient to reproduce the search experiment. Native extraction is a separate, slower operation with approximately1GB of model assets. It was performed on CPU with two Torch threads; the original32 native/manual attention comparisons have exactly zero output disagreement.

Install the pinned `requirements.txt` in Python3.12. The original extractor is sealed and deliberately retains its original sibling-book layout. `prepare_portable.py` stages that layout in a temporary directory without editing the original script or overwriting saved inputs:

```sh
.venv/bin/python prepare_portable.py --assets-only
.venv/bin/python prepare_portable.py
```

The first command downloads or reuses and verifies assets, then stops without inference. The second runs fresh Torch extraction in its own process, compares every array element, document choice and parity record with the saved inputs, then discards the temporary directory. The wrapper never imports FAISS. A changed upstream asset fails its SHA256 check; it is not silently accepted. Model weights remain excluded from Git and the website.

Model: Qwen/Qwen2.5-0.5B, revision060db6499f32faf8b98477b0a26969ef7d8b9987; model card says Apache2. All eight individual file hashes are in `sources/model-acquisition.json`. Book URLs/hashes are in `inputs/cohort.json`; full Project Gutenberg text files retain their source notices. Check the source’s terms for your jurisdiction before redistributing text. No paper PDF or model weights are bundled.

The initial extraction is complete and validated. A second complete search execution is also complete. Those facts do not imply that the optional portable extraction wrapper itself has already completed a second model forward pass; its asset-staging path is checked separately.
