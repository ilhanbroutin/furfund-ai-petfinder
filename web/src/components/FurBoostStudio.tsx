import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  Download,
  Heart,
  Loader2,
  Sparkles,
  Upload,
  Wand2,
  AlertCircle,
  Cpu,
} from 'lucide-react';
import {
  CropCandidateResult,
  PawpularityResult,
  runAutoCropOptimize,
  scoreImageElement,
} from '../ml/pawpularityEngine';
import { renderSupporterCard } from '../utils/cardGenerator';
import { DonationIntent, SamplePet, StudioSample } from '../types';

interface Props {
  studioSamples: StudioSample[];
  pairedRescue: SamplePet | null;
  onRequestCheckout: (intent: DonationIntent) => void;
}

export const FurBoostStudio: React.FC<Props> = ({ studioSamples, pairedRescue, onRequestCheckout }) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedUrl, setSelectedUrl] = useState<string>('');
  const [petName, setPetName] = useState<string>('Mochi');
  const [status, setStatus] = useState<'idle' | 'loading_model' | 'scoring' | 'optimizing' | 'ready' | 'error'>('idle');
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [result, setResult] = useState<PawpularityResult | null>(null);
  const [cropRun, setCropRun] = useState<{
    candidates: CropCandidateResult[];
    best: CropCandidateResult;
    originalScore: number;
    totalMs: number;
  } | null>(null);
  const [cardUrl, setCardUrl] = useState<string>('');
  const [cardUnlocked, setCardUnlocked] = useState<boolean>(false);
  const imgElRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!selectedUrl && studioSamples.length > 0) {
      loadAndScore(studioSamples[1].image);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studioSamples]);

  const loadAndScore = async (url: string) => {
    setSelectedUrl(url);
    setCropRun(null);
    setCardUnlocked(false);
    setErrorMsg('');
    setStatus('loading_model');

    try {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Could not decode image'));
        img.src = url;
      });
      imgElRef.current = img;
      setStatus('scoring');
      const res = await scoreImageElement(img);
      setResult(res);
      setStatus('ready');

      const preview = await renderSupporterCard({
        photoUrl: url,
        petName,
        pawpularityScore: res.score,
        liftDelta: 0,
        pairedRescueName: pairedRescue?.name ?? 'Kopi (SPCA Selangor)',
        donationRm: 20,
        unlocked: false,
      });
      setCardUrl(preview);
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'ONNX inference failed');
    }
  };

  useEffect(() => {
    if (!result) return;
    const activePhoto = cropRun ? cropRun.best.dataUrl : selectedUrl;
    const activeScore = cropRun ? cropRun.best.score : result.score;
    const delta = cropRun ? Math.max(0, cropRun.best.deltaFromOriginal) : 0;
    if (!activePhoto) return;
    renderSupporterCard({
      photoUrl: activePhoto,
      petName,
      pawpularityScore: activeScore,
      liftDelta: delta,
      pairedRescueName: pairedRescue?.name ?? 'Urgent Rescue Pet',
      donationRm: 20,
      unlocked: cardUnlocked,
    })
      .then(setCardUrl)
      .catch(() => undefined);
  }, [petName, cardUnlocked, cropRun, result, selectedUrl, pairedRescue]);

  const handleFileUpload = (file: File | undefined) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    loadAndScore(url);
  };

  const handleAutoCrop = async () => {
    if (!imgElRef.current) return;
    setStatus('optimizing');
    try {
      const opt = await runAutoCropOptimize(imgElRef.current);
      setCropRun(opt);
      setStatus('ready');
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Optimization failed');
    }
  };

  const handleUnlockCheckout = () => {
    onRequestCheckout({
      source: 'studio_card',
      petName: pairedRescue?.name ?? 'Urgent Rescue Pet',
      amountRm: 20,
      description: `Unlock your watermark-free HD Pawpularity Card for "${petName}" while funding care for ${pairedRescue?.name ?? 'a high-risk shelter pet'}.`,
      onComplete: () => setCardUnlocked(true),
    });
  };

  const handleDownloadCard = () => {
    if (!cardUrl) return;
    const a = document.createElement('a');
    a.href = cardUrl;
    a.download = `furfund-card-${(petName || 'pet').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.png`;
    a.click();
  };

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="card p-5 bg-gradient-to-r from-brand-50 via-white to-warm-50 border-brand-200/70">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-brand-700">
              <Cpu className="h-3.5 w-3.5" /> In-Browser ONNX Vision Model • $0.00 Server Cost
            </div>
            <h2 className="mt-1 text-2xl font-extrabold text-slate-900">FurBoost Photo Studio</h2>
            <p className="mt-1 max-w-2xl text-sm text-slate-600">
              Upload any pet photo to run our EfficientNet-B0 multi-task model directly in your browser. Optimize framing
              with <strong>6-candidate AI Auto-Crop</strong>, then unlock an HD supporter card paired with an urgent rescue pet.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileUpload(e.target.files?.[0])}
            />
            <button onClick={() => fileInputRef.current?.click()} className="btn-primary">
              <Upload className="h-4 w-4" /> Upload Fresh Photo
            </button>
          </div>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0" /> {errorMsg}
        </div>
      )}

      {/* Sample picker */}
      <div className="card p-4">
        <div className="flex items-center justify-between mb-2.5">
          <span className="text-xs font-bold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
            <Camera className="h-3.5 w-3.5" /> Or test starter-dataset photos
          </span>
          <span className="text-[11px] text-slate-400">PetFinder.my Pawpularity Dataset</span>
        </div>
        <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
          {studioSamples.map((s) => (
            <button
              key={s.id}
              onClick={() => loadAndScore(s.image)}
              className={`group relative overflow-hidden rounded-xl border-2 text-left transition ${
                selectedUrl === s.image ? 'border-brand-600 ring-2 ring-brand-500/20' : 'border-slate-200 hover:border-slate-300'
              }`}
            >
              <img src={s.image} alt={s.label} className="h-20 w-full object-cover" />
              <div className="bg-white/95 px-2 py-1 text-[10px] font-semibold text-slate-700 truncate">
                {s.label}
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Main workspace grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Image & Auto-Crop */}
        <div className="lg:col-span-7 space-y-5">
          <div className="card p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-3">
                <div className="rounded-xl bg-slate-900 px-3.5 py-2 text-white">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-brand-200">Pawpularity</div>
                  <div className="text-2xl font-extrabold leading-tight" data-testid="pawpularity-score">
                    {status === 'loading_model' || status === 'scoring'
                      ? '…'
                      : result
                        ? (cropRun ? cropRun.best.score : result.score).toFixed(1)
                        : '—'}
                  </div>
                </div>
                {cropRun && (
                  <div className="rounded-xl bg-warm-50 border border-warm-200 px-3 py-2">
                    <div className="text-[10px] font-bold uppercase tracking-wide text-warm-700">Auto-Crop Delta</div>
                    <div className="text-lg font-extrabold text-warm-700">
                      {cropRun.best.deltaFromOriginal >= 0 ? '+' : ''}
                      {cropRun.best.deltaFromOriginal.toFixed(1)} pts
                    </div>
                  </div>
                )}
                {result && (
                  <div className="text-xs text-slate-500">
                    <div>Model: <strong>EfficientNet-B0 ONNX</strong></div>
                    <div>Inference: <strong>{result.latencyMs} ms</strong> (local CPU WASM)</div>
                  </div>
                )}
              </div>
              <button
                onClick={handleAutoCrop}
                disabled={status !== 'ready' || !imgElRef.current}
                className="btn-warm"
                data-testid="btn-auto-crop"
              >
                {status === 'optimizing' ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Scoring 6 crops…
                  </>
                ) : (
                  <>
                    <Wand2 className="h-4 w-4" /> AI Auto-Crop &amp; Enhance
                  </>
                )}
              </button>
            </div>

            {/* Before / After display */}
            <div className={`grid gap-3 ${cropRun ? 'grid-cols-1 sm:grid-cols-2' : 'grid-cols-1'}`}>
              <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-100">
                <div className="absolute left-2.5 top-2.5 z-10 rounded-lg bg-slate-900/75 px-2.5 py-1 text-[11px] font-bold text-white">
                  Original {result ? `• ${result.score.toFixed(1)}` : ''}
                </div>
                {selectedUrl ? (
                  <img src={selectedUrl} alt="Original pet" className="h-72 w-full object-cover" />
                ) : (
                  <div className="h-72 flex items-center justify-center text-slate-400 text-sm">Select or upload a photo</div>
                )}
                {(status === 'loading_model' || status === 'scoring') && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-900/45 text-white gap-2 backdrop-blur-[2px]">
                    <Loader2 className="h-7 w-7 animate-spin" />
                    <span className="text-xs font-semibold">
                      {status === 'loading_model' ? 'Loading ONNX model (~16 MB cached)…' : 'Running inference…'}
                    </span>
                  </div>
                )}
              </div>

              {cropRun && (
                <div
                  className="relative overflow-hidden rounded-xl border-2 border-brand-500 bg-slate-100"
                  data-testid="autocrop-result"
                >
                  <div className="absolute left-2.5 top-2.5 z-10 rounded-lg bg-brand-700 px-2.5 py-1 text-[11px] font-bold text-white flex items-center gap-1">
                    <Sparkles className="h-3 w-3" /> Best: {cropRun.best.label} • {cropRun.best.score.toFixed(1)}
                  </div>
                  <img src={cropRun.best.dataUrl} alt="Optimized pet" className="h-72 w-full object-cover" />
                </div>
              )}
            </div>

            {/* Candidate breakdown */}
            {cropRun && (
              <div className="mt-4">
                <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
                  <span className="font-semibold uppercase tracking-wide">6-Candidate Live ONNX Benchmark</span>
                  <span>Total: {cropRun.totalMs} ms</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {cropRun.candidates.map((c) => {
                    const isBest = c.id === cropRun.best.id;
                    return (
                      <div
                        key={c.id}
                        className={`rounded-xl border p-2 text-xs ${
                          isBest ? 'border-brand-600 bg-brand-50/70' : 'border-slate-200 bg-slate-50/60'
                        }`}
                      >
                        <div className="flex items-center justify-between font-bold text-slate-800">
                          <span className="truncate">{c.label}</span>
                          {isBest && <Check className="h-3.5 w-3.5 text-brand-700 shrink-0" />}
                        </div>
                        <div className="mt-0.5 flex items-center justify-between text-slate-600">
                          <span>Score: <strong>{c.score.toFixed(1)}</strong></span>
                          <span className={c.deltaFromOriginal > 0 ? 'text-brand-700 font-bold' : 'text-slate-400'}>
                            {c.deltaFromOriginal >= 0 ? '+' : ''}{c.deltaFromOriginal.toFixed(1)}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* 12 Composition Attributes & Tips */}
          {result && (
            <div className="card p-5">
              <h3 className="text-sm font-bold text-slate-900 mb-3">12 Multi-Task Composition Diagnostics</h3>
              <div className="flex flex-wrap gap-2 mb-4">
                {result.attrs.map((a) => {
                  const pct = Math.round(a.prob * 100);
                  const active = pct >= 40;
                  const cls = a.isWarning
                    ? active
                      ? 'bg-red-50 text-red-700 border-red-200'
                      : 'bg-slate-50 text-slate-500 border-slate-200'
                    : active
                      ? 'bg-brand-50 text-brand-800 border-brand-200'
                      : 'bg-slate-50 text-slate-500 border-slate-200';
                  return (
                    <span key={a.name} className={`rounded-full border px-2.5 py-1 text-xs font-semibold ${cls}`}>
                      {a.name}: {pct}%
                    </span>
                  );
                })}
              </div>
              <div className="space-y-1.5">
                {result.tips.map((tip, idx) => (
                  <div key={idx} className="rounded-xl bg-slate-50 border border-slate-200/80 px-3 py-2 text-xs text-slate-700">
                    • {tip}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right: Shareable Supporter Card & Micro-Donation */}
        <div className="lg:col-span-5">
          <div className="card p-5 sticky top-20">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">Shareable Supporter Card</h3>
                <p className="text-xs text-slate-500">Premium digital perk that funds urgent shelter care</p>
              </div>
              {cardUnlocked ? (
                <span className="rounded-full bg-brand-100 px-2.5 py-1 text-[11px] font-bold text-brand-800">
                  HD UNLOCKED
                </span>
              ) : (
                <span className="rounded-full bg-warm-100 px-2.5 py-1 text-[11px] font-bold text-warm-700">
                  PREVIEW
                </span>
              )}
            </div>

            <div className="mb-3">
              <label className="label-text">Your Pet&apos;s Name</label>
              <input
                type="text"
                value={petName}
                onChange={(e) => setPetName(e.target.value)}
                maxLength={24}
                className="input-field"
                placeholder="e.g. Mochi, Bella, Milo"
              />
            </div>

            {cardUrl ? (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-100 shadow-inner">
                <img src={cardUrl} alt="Supporter card preview" className="w-full h-auto" />
              </div>
            ) : (
              <div className="h-80 rounded-xl bg-slate-100 flex items-center justify-center text-sm text-slate-400">
                Generating card preview…
              </div>
            )}

            {pairedRescue && (
              <div className="mt-3 rounded-xl bg-brand-50/70 border border-brand-200 p-3 flex items-center gap-3">
                <img
                  src={pairedRescue.image}
                  alt={pairedRescue.name}
                  className="h-12 w-12 rounded-lg object-cover border border-white shadow-sm"
                />
                <div className="text-xs">
                  <div className="font-bold text-slate-900">Paired Urgent Rescue: {pairedRescue.name}</div>
                  <div className="text-slate-600">
                    {pairedRescue.species} · {pairedRescue.state_label} · High-risk shelter stay ({Math.round(pairedRescue.oof_urgency_p4 * 100)}%)
                  </div>
                </div>
              </div>
            )}

            <div className="mt-4 space-y-2">
              {cardUnlocked ? (
                <button onClick={handleDownloadCard} className="btn-primary w-full py-3" data-testid="btn-download-hd">
                  <Download className="h-4 w-4" /> Download Watermark-Free HD PNG (1080×1350)
                </button>
              ) : (
                <button
                  onClick={handleUnlockCheckout}
                  disabled={!result}
                  className="btn-warm w-full py-3"
                  data-testid="btn-unlock-card"
                >
                  <Heart className="h-4 w-4" /> Unlock HD Card &amp; Donate RM 20 (Simulated)
                </button>
              )}
              <p className="text-center text-[11px] text-slate-500">
                Zero physical shipping • 100% digital perk • Simulated sandbox checkout
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
