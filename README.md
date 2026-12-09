# SatelliteVision — corrected integrated application

## What this package contains
- Flask web application and the supplied SatelliteVision UI
- Full-run SRCNN best checkpoint (not the quick-test checkpoint)
- ESRGAN PSNR-oriented generator checkpoint for live inference
- Final GAN generator checkpoint retained for reference
- Supplied full-run held-out evaluation metrics (1,419 paired EuroSAT test images)
- PDF report download endpoint

## Run on Windows
Use Python 3.13 (64-bit) with a TensorFlow 2.21-compatible environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and keep the terminal open while using the application.

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Model checkpoints selected
- `models/srcnn_best.keras`: best SRCNN checkpoint from the full-run SRCNN experiment.
- `models/esrgan_generator_psnr_stage.keras`: ESRGAN generator's PSNR-oriented checkpoint. It was selected for live inference because the supplied full-run evaluation reports better pixel-fidelity metrics than the final GAN checkpoint.
- `models/esrgan_generator_final.keras`: retained as the GAN-fine-tuned checkpoint for reference; not selected by default.

## Important project limitations
- Both models were trained for ×2 super-resolution on paired EuroSAT images (HR 64×64, LR 32×32) created by bicubic downsampling.
- They are not general-purpose deblurring models. Motion blur, defocus blur, severe noise, or different sensor degradation may not be corrected well.
- For an arbitrary uploaded LR image, the original sharp HR reference is unknown. PSNR, SSIM and MSE therefore cannot honestly be calculated for that individual upload. The app shows inference time and visual outputs.
- The Performance Analysis page uses the supplied held-out test-set evaluation. It is not a metric calculation for the current arbitrary upload.
- The current PDF report contains both the current upload's visual outputs/timings and the supplied held-out test-set evaluation.

## Notes
- The app limits the longest input side to 256 pixels to keep CPU memory and processing time manageable.
- The training dataset itself is not included. It is not required to run inference with the supplied trained checkpoints.
- The original project ZIP did not contain a PDF report-generation route; this package adds one at `/api/report`.
