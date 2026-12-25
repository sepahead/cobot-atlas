# Historical Cloud Generation Scripts (`scripts/cloud/`)

These scripts produced the initial cloud-generated `cobot-atlas` deposit archived under
Hugging Face DOI `10.57967/hf/9199` (revision `425eef2`) and Zenodo `v1.0.0`.

They are retained for provenance and auditability. For new offline local generation,
procedural PBR synthesis, or SOTA++ Agentic Vision QA on Apple Silicon, use
[`../local/`](../local/README.md).

| File | Role |
| --- | --- |
| `generate_meshes.py` | Primary single-process cloud text-to-image → image-to-3D generator |
| `generate_meshes_parallel.py` | Multi-worker parallel cloud generator |
| `generate_meshes_robust.py` | Retry-hardened cloud generator |
| `generate_meshes_supplement.py` | Supplemental category cloud generator |
| `batch_submit.py`, `batch_submit_v2.py` | Asynchronous batch submission helpers |
| `parallel_spawn*.py`, `launch_swarm.sh` | Parallel worker launch utilities |
| `create_industrial_manifest.py`, `extend_industrial_queue.py` | Industrial manifest & queue builders |
| `check_progress.py`, `monitor_progress.sh` | Progress inspection scripts |
| `verify_and_document.py` | Manifest-to-output inventory verification |
