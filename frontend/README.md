# Frontend (Next.js)

```bash
npm install
npm run dev        # http://localhost:3000
```

The backend URL defaults to `http://localhost:8000`. To change it, copy `.env.example` to `.env.local` and edit `NEXT_PUBLIC_API_URL`.

- `src/app/page.tsx` is the page (record, classify, show results)
- `src/lib/audio.ts` records raw PCM from the mic, resamples to 16 kHz and encodes a WAV
- `src/lib/api.ts` talks to the FastAPI backend
- `src/app/globals.css` holds all styling, so the UI polish pass mostly happens in that one file
- `public/pcm-recorder.js` is the AudioWorklet that captures microphone samples
