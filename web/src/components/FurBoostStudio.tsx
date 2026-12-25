import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  Download,
  Loader2,
  Upload,
  Crop,
  AlertCircle,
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
        img.onerror = () => reject(new Error('Could not decode that image file. Try a standard JPG or PNG photo.'));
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
        pairedRescueName: pairedRescue?.name ?? 'Kopi',
        donationRm: 20,
        unlocked: false,
      });
      setCardUrl(preview);
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'The vision model failed to load in this browser.');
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
      pairedRescueName: pairedRescue?.name ?? 'Kopi',
      donationRm: 20,
      unlocked: cardUnlocked,
    })
      .then(setCardUrl)
      .catch(() => undefined);
  }, [petName, cardUnlocked, cropRun, result, selectedUrl, pairedRescue]);

  const handleFileUpload = (file: File | undefined) => {
    if (!file) return;
    loadAndScore(URL.createObjectURL(file));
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
      setErrorMsg(err instanceof Error ? err.message : 'Crop testing failed. Try uploading a larger photo.');
    }
  };

  const handleUnlockCheckout = () => {
    onRequestCheckout({
      source: 'studio_card',
      petName: pairedRescue?.name ?? 'a shelter pet',
      amountRm: 20,
      description: `Unlocks the clean 1080×1350 supporter card for ${petName || 'your pet'} and logs a test pledge for ${pairedRescue?.name ?? 'a shelter pet'}.`,
      onComplete: () => setCardUnlocked(true),
    });
  };

  const handleDownloadCard = () => {
    if (!cardUrl) return;
    const a = document.createElement('a');
    a.href = cardUrl;
    a.download = `furfund-print-${(petName || 'pet').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.png`;
    a.click();
  };

  const activeScore = result ? (cropRun ? cropRun.best.score : result.score) : null;

  return (
    <div className="space-y-10">
      {/* Intro heading + actions — clean editorial left-alignment, zero gradient banner */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 border-b border-rule pb-6">
        <div className="max-w-[64ch]">
          <h1 className="text-3xl sm:text-4xl font-bold leading-tight text-ink">
            Turn a better pet photo into shelter funding
          </h1>
          <p className="mt-2 text-base text-muted leading-relaxed">
            Score any photo privately in your browser, test six crops to find the strongest frame,
            and unlock a clean print card paired with a shelter animal waiting for care.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files?.[0])}
          />
          <button onClick={() => fileInputRef.current?.click()} className="btn-outline">
            <Upload className="h-4 w-4" />
            Upload a pet photo
          </button>
          <button
            onClick={handleAutoCrop}
            disabled={status !== 'ready' || !imgElRef.current}
            className="btn-cobalt"
            data-testid="btn-auto-crop"
          >
            {status === 'optimizing' ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Testing six crops
              </>
            ) : (
              <>
                <Crop className="h-4 w-4" />
                Find best crop
              </>
            )}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="border-l-4 border-crimson bg-crimson-soft/60 px-4 py-3 text-sm text-crimson flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Signature 60/40 Studio Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
        {/* Left column: Photo stage with cobalt crop-loupe brackets */}
        <div className="lg:col-span-7 space-y-8">
          <div className="space-y-3">
            {/* Darkroom stage */}
            <div
              className={`bg-tint p-3 sm:p-4 border border-rule ${
                cropRun ? 'grid grid-cols-1 sm:grid-cols-2 gap-3' : ''
              }`}
            >
              <div className={`crop-frame overflow-hidden bg-paper ${status === 'optimizing' ? 'is-scanning' : ''}`}>
                {!cropRun && (
                  <>
                    <span className="crop-corner crop-corner-tl" />
                    <span className="crop-corner crop-corner-tr" />
                    <span className="crop-corner crop-corner-bl" />
                    <span className="crop-corner crop-corner-br" />
                  </>
                )}
                {selectedUrl ? (
                  <img
                    src={selectedUrl}
                    alt="Original pet photo"
                    className="h-[340px] sm:h-[400px] w-full object-cover block"
                  />
                ) : (
                  <div className="h-[340px] sm:h-[400px] flex items-center justify-center text-sm text-muted">
                    Choose a sample below or upload a photo to begin
                  </div>
                )}
                {cropRun && (
                  <span className="absolute bottom-2.5 left-2.5 bg-paper/95 border border-rule px-2.5 py-1 text-xs font-semibold text-ink tabular">
                    Original {(cropRun ? cropRun.originalScore : result?.score)?.toFixed(1) ?? ''}
                  </span>
                )}
                {(status === 'loading_model' || status === 'scoring') && (
                  <div className="absolute inset-0 bg-paper/75 backdrop-blur-[2px] flex flex-col items-center justify-center gap-2 text-ink">
                    <Loader2 className="h-6 w-6 animate-spin text-cobalt" />
                    <span className="text-sm font-medium">
                      {status === 'loading_model'
                        ? 'Loading local vision model (cached after first visit)'
                        : 'Scoring photograph'}
                    </span>
                  </div>
                )}
              </div>

              {cropRun && (
                <div className="crop-frame overflow-hidden bg-paper" data-testid="autocrop-result">
                  <span className="crop-corner crop-corner-tl" />
                  <span className="crop-corner crop-corner-tr" />
                  <span className="crop-corner crop-corner-bl" />
                  <span className="crop-corner crop-corner-br" />
                  <img
                    src={cropRun.best.dataUrl}
                    alt={`Best crop: ${cropRun.best.label}`}
                    className="h-[340px] sm:h-[400px] w-full object-cover block"
                  />
                  <span className="absolute bottom-2.5 left-2.5 bg-cobalt px-2.5 py-1 text-xs font-semibold text-paper tabular">
                    Best: {cropRun.best.label} ({cropRun.best.score.toFixed(1)})
                  </span>
                </div>
              )}
            </div>

            {/* Integrated readout strip */}
            <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-rule pb-4">
              <div className="flex items-baseline gap-6">
                <div>
                  <span className="text-xs text-muted block">Photo appeal score</span>
                  <span
                    className="font-display text-3xl font-bold text-ink tabular"
                    data-testid="pawpularity-score"
                  >
                    {status === 'loading_model' || status === 'scoring'
                      ? '—'
                      : activeScore !== null
                        ? activeScore.toFixed(1)
                        : '—'}
                  </span>
                  <span className="text-sm text-muted ml-1">out of 100</span>
                </div>

                {cropRun && (
                  <div>
                    <span className="text-xs text-muted block">Change from crop</span>
                    <span
                      className={`font-display text-2xl font-bold tabular ${
                        cropRun.best.deltaFromOriginal > 0 ? 'text-cobalt' : 'text-ink'
                      }`}
                    >
                      {cropRun.best.deltaFromOriginal >= 0 ? '+' : ''}
                      {cropRun.best.deltaFromOriginal.toFixed(1)}
                    </span>
                  </div>
                )}
              </div>

              {result && (
                <p className="text-xs text-muted tabular">
                  Scored locally with EfficientNet-B0 in {result.latencyMs} ms. Photo never leaves this device.
                </p>
              )}
            </div>

            {/* Horizontal starter filmstrip */}
            <div>
              <div className="flex items-baseline justify-between mb-2">
                <span className="text-xs font-semibold text-ink">Sample photos from starter dataset</span>
                <span className="text-xs text-muted">Click any frame to score</span>
              </div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
                {studioSamples.map((s) => {
                  const active = selectedUrl === s.image;
                  return (
                    <button
                      key={s.id}
                      onClick={() => loadAndScore(s.image)}
                      className={`group text-left transition-opacity ${
                        active ? 'opacity-100' : 'opacity-75 hover:opacity-100'
                      }`}
                    >
                      <div
                        className={`overflow-hidden border-2 rounded-[4px] ${
                          active ? 'border-cobalt' : 'border-transparent'
                        }`}
                      >
                        <img src={s.image} alt={s.label} className="h-16 w-full object-cover block" />
                      </div>
                      <span
                        className={`mt-1 block text-[11px] truncate ${
                          active ? 'font-semibold text-cobalt' : 'text-muted'
                        }`}
                      >
                        {s.label}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* 6-candidate crop ledger table */}
          {cropRun && (
            <div>
              <div className="flex items-baseline justify-between mb-2">
                <h2 className="text-lg font-bold text-ink">Crop test results</h2>
                <span className="text-xs text-muted tabular">
                  Six frames tested in {cropRun.totalMs} ms
                </span>
              </div>
              <table className="w-full text-sm border-t border-rule">
                <thead>
                  <tr className="border-b border-rule text-left text-xs text-muted">
                    <th className="py-2 font-medium">Frame option</th>
                    <th className="py-2 text-right font-medium">Score</th>
                    <th className="py-2 text-right font-medium">Change</th>
                    <th className="py-2 text-right font-medium">Time</th>
                  </tr>
                </thead>
                <tbody>
                  {cropRun.candidates.map((c) => {
                    const isBest = c.id === cropRun.best.id;
                    return (
                      <tr
                        key={c.id}
                        className={`border-b border-rule/70 ${isBest ? 'bg-cobalt-soft/55 font-semibold' : ''}`}
                      >
                        <td className="py-2.5 flex items-center gap-2 text-ink">
                          {isBest && <Check className="h-4 w-4 text-cobalt shrink-0" />}
                          <span>{c.label}</span>
                        </td>
                        <td className="py-2.5 text-right tabular">{c.score.toFixed(1)}</td>
                        <td
                          className={`py-2.5 text-right tabular ${
                            c.deltaFromOriginal > 0 ? 'text-cobalt' : 'text-muted'
                          }`}
                        >
                          {c.deltaFromOriginal >= 0 ? '+' : ''}
                          {c.deltaFromOriginal.toFixed(1)}
                        </td>
                        <td className="py-2.5 text-right text-muted tabular">{c.latencyMs} ms</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Flat 2-column composition diagnostics (no pill clutter) */}
          {result && (
            <div className="pt-2">
              <h2 className="text-lg font-bold text-ink mb-1">What the model sees</h2>
              <p className="text-sm text-muted mb-4 max-w-[60ch]">
                {result.tips[0]}
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-2.5 border-t border-rule pt-4">
                {result.attrs.map((a) => {
                  const pct = Math.round(a.prob * 100);
                  const barColor = a.isWarning
                    ? pct >= 40
                      ? 'bg-crimson'
                      : 'bg-rule'
                    : pct >= 40
                      ? 'bg-cobalt'
                      : 'bg-rule';
                  return (
                    <div key={a.name} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className={a.isWarning && pct >= 40 ? 'font-semibold text-crimson' : 'text-ink'}>
                          {a.name}
                        </span>
                        <span className="text-muted tabular">{pct}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-tint overflow-hidden rounded-[2px]">
                        <div className={`h-full ${barColor}`} style={{ width: `${Math.max(2, pct)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
              {result.tips.length > 1 && (
                <ul className="mt-4 space-y-1 text-sm text-muted list-disc pl-5">
                  {result.tips.slice(1).map((tip, idx) => (
                    <li key={idx}>{tip}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Right column: Open Supporter Card studio */}
        <div className="lg:col-span-5 lg:sticky lg:top-20 space-y-5">
          <div className="flex items-baseline justify-between border-b border-rule pb-2">
            <h2 className="text-lg font-bold text-ink">Supporter print card</h2>
            <span
              className={`text-xs font-semibold ${
                cardUnlocked ? 'text-forest' : 'text-muted'
              }`}
            >
              {cardUnlocked ? 'HD edition ready' : 'Preview copy'}
            </span>
          </div>

          <div>
            <label htmlFor="pet-name-input" className="field-label">
              Pet name on card
            </label>
            <input
              id="pet-name-input"
              type="text"
              value={petName}
              onChange={(e) => setPetName(e.target.value)}
              maxLength={24}
              className="field"
              placeholder="For example: Mochi, Bella, Milo"
            />
          </div>

          {cardUrl ? (
            <div className="border border-rule bg-tint p-2">
              <img src={cardUrl} alt="Supporter card preview" className="w-full h-auto block" />
            </div>
          ) : (
            <div className="h-80 border border-rule bg-tint flex items-center justify-center text-sm text-muted">
              Preparing preview card
            </div>
          )}

          {pairedRescue && (
            <div className="flex items-center gap-3.5 border-l-4 border-marigold pl-3.5 py-1">
              <img
                src={pairedRescue.image}
                alt={pairedRescue.name}
                className="h-12 w-12 object-cover rounded-[4px] border border-rule shrink-0"
              />
              <div className="text-xs leading-relaxed">
                <p className="font-semibold text-ink">
                  Paired with {pairedRescue.name} in {pairedRescue.state_label}
                </p>
                <p className="text-muted">
                  Estimated {Math.round(pairedRescue.oof_urgency_p4 * 100)}% risk of waiting past 100 days.
                </p>
              </div>
            </div>
          )}

          <div className="space-y-2 pt-1">
            {cardUnlocked ? (
              <button
                onClick={handleDownloadCard}
                className="btn-cobalt w-full py-3"
                data-testid="btn-download-hd"
              >
                <Download className="h-4 w-4" />
                Download HD PNG (1080×1350)
              </button>
            ) : (
              <button
                onClick={handleUnlockCheckout}
                disabled={!result}
                className="btn-marigold w-full py-3"
                data-testid="btn-unlock-card"
              >
                Donate RM 20 to download HD card
              </button>
            )}
            <p className="text-xs text-muted">
              Digital download with no shipping. Uses sandbox checkout so nothing is charged.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
