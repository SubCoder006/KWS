# Speech Command Recognition (ANN / CNN)

Say one of 10 words (yes, no, up, down, left, right, on, off, stop, go) into your browser microphone and a neural network tells you which one it heard. Silence and "other words" are classes too, so 12 classes in total.

```
kws-app/
├── backend/            FastAPI server + the shared ML package
│   ├── kws/            features.py (MFCC), model.py (MLP + CNN), checkpoint.py   <- used by BOTH training and serving
│   ├── app.py          POST /predict, GET /health, POST /reload, /samples (record your own voice)
│   ├── my_voice/       your recorded clips (created when you record)
│   ├── models/         put kws_model.pt here
│   └── make_dummy_checkpoint.py
├── training/
│   ├── train.py        trains, evaluates, writes checkpoint + plots (run on Colab)
│   └── colab.ipynb     ready-made Colab notebook
└── frontend/           Next.js app (mic recording, results UI)
```

## 1. Try the whole app first (untrained demo model, 5 minutes)

A placeholder checkpoint is already in `backend/models/`, so you can check that everything is wired up before training. Its predictions are random and the UI says so.

```bash
# terminal 1: backend
cd backend
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt                          # CPU build: see pytorch.org for the right torch command
uvicorn app:app --reload --port 8000

# terminal 2: frontend
cd frontend
npm install
npm run dev                                              # open http://localhost:3000
```

## 2. Train on Colab (free GPU)

1. Zip this folder (`kws-app.zip`) and open `training/colab.ipynb` in Google Colab (File > Upload notebook), or make a new notebook.
2. Runtime > Change runtime type > **T4 GPU**.
3. Upload `kws-app.zip` in the Files panel and run the cells:

```python
!unzip -q kws-app.zip -d /content
%cd /content/kws-app
!pip -q install soundfile
!python training/train.py --arch cnn --data-dir /content/data --out /content/out/kws_cnn.pt
```

Training takes a few minutes on a T4 (the dataset download is ~2.3 GB). Run it a second time with `--arch mlp --out /content/out/kws_mlp.pt` to get the ANN-vs-CNN comparison for your report.

4. Download the outputs (`kws_cnn.pt`, `kws_cnn.metrics.json`, `kws_cnn_confusion.png`, `kws_cnn_snr.png`):

```python
from google.colab import files
for f in ["kws_cnn.pt", "kws_cnn.metrics.json", "kws_cnn_confusion.png", "kws_cnn_snr.png"]:
    files.download(f"/content/out/{f}")
```

## 3. Use the trained model locally

Copy the downloaded checkpoint to **`backend/models/kws_model.pt`** (overwrite the placeholder), then click "reload the model" in the UI or restart uvicorn.

The green status line should read *Model ready · CNN · XX% test accuracy · transfer check passed*.

### How you know it is really working

- **Transfer check (automatic):** at training time the script stores one test clip and the logits the model produced for it. When the server loads the file it runs that clip again and compares. "transfer check passed" means features and weights behave identically to Colab. If it says FAILED, the Python or library versions differ.
- **Test accuracy:** the number shown comes from the official Speech Commands test split (speakers never seen in training).
- **Your own voice:** say each word 5 to 10 times. Real mic audio is usually a bit worse than the dataset. If one word is always wrong, add more noise augmentation or train longer.
- **Silence and noise:** stay quiet and click the mic; the answer should be "Silence" or "Not sure", not a confident word.

## 4. Improve accuracy with your own voice

The model is trained on thousands of other speakers, so it can be weaker on your voice, accent or microphone. Recording your own clips and training on them is the biggest single improvement.

1. Run the backend and frontend, then open **http://localhost:3000/record** (or click "Some words wrong?" on the main page).
2. Pick a word, click the mic (or press Space) and say it once. Aim for **30+ clips per word, 50+ for the words that fail most** (for example *yes*). Vary distance, speed and loudness a little. Also record some **Silence** (the quiet room) so noise is not mistaken for a word.
3. Your clips are saved as 1 s, 16 kHz WAV files in `backend/my_voice/<word>/`. Zip that folder as `my_voice.zip`.
4. In Colab, upload `my_voice.zip` next to `kws-app.zip` and run the **"Train with YOUR voice"** cells of the notebook. The command is:
   ```bash
   python training/train.py --arch cnn --data-dir /content/data --my-voice-dir /content/my_voice --out /content/out/kws_cnn_myvoice.pt
   ```
   Every 5th clip of each word is held out and the script prints your accuracy on those clips, word by word. Your remaining clips are repeated 8 times in the training set (`--my-voice-repeat`) so they carry weight next to the ~30k dataset clips.
5. Download `kws_cnn_myvoice.pt`, rename it to `kws_model.pt`, put it in `backend/models/` and reload the model.

Notes: the held-out clips come from the same recording sessions as your training clips, so that number is a bit optimistic. The real test is speaking to the app afterwards. You can record more at any time and retrain; clips from earlier sessions are kept.

## What the model does

1. **Audio:** 1 second at 16 kHz. The browser records 2 s, converts to 16 kHz WAV and the server keeps the loudest 1 s window.
2. **Features:** 40 MFCCs x 101 frames (25 ms window, 10 ms hop, 64 mel bands), normalised per coefficient.
3. **Models:** `mlp` (2.2M params, plain ANN baseline) and `cnn` (94k params, usually several points better).
4. **Training tricks:** random time shift, background-noise mixing at 0 to 25 dB SNR, time masking, label smoothing, one-cycle LR, early stopping.
5. **Evaluation:** accuracy, per-class precision/recall, confusion matrix and an **accuracy-vs-SNR** curve for white and background noise (the plot for your report).

## Troubleshooting

| Symptom | Fix |
|---|---|
| UI says "Backend offline" | Start uvicorn in `backend/` on port 8000 (or set `NEXT_PUBLIC_API_URL`) |
| "Demo model (untrained)" | Copy your Colab `kws_model.pt` to `backend/models/` and reload |
| Mic does nothing | The browser needs `localhost` or https, and microphone permission |
| Always predicts one word | Check the transfer-check status; speak closer to the mic; check the input device in the OS |
| `transfer check FAILED` | Use similar torch/torchaudio versions in Colab and locally |
| Dataset download fails or is interrupted | Re-run the command; an unfinished download restarts, a finished one is reused |

## Ideas for the report and for extending it

- ANN vs CNN: accuracy, parameters, inference time.
- Feature comparison: MFCC vs log-mel (change `FeatureExtractor`).
- Noise robustness plot (generated for you), then retrain without noise augmentation to show the difference.
- Quantize the CNN (`torch.ao.quantization`) and compare size and accuracy.
- Add your own words by recording clips and extending `TARGETS` in `train.py`.
