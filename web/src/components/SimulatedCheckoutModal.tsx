import React, { useState } from 'react';
import { CheckCircle2, CreditCard, ShieldCheck, Smartphone, X, Sparkles } from 'lucide-react';
import { DonationIntent } from '../types';

interface Props {
  intent: DonationIntent | null;
  onClose: () => void;
  onSimulatedSuccess: (amountRm: number, method: string, intent: DonationIntent) => void;
}

const AMOUNTS_RM = [10, 20, 45, 100];
const METHODS = [
  { id: 'DuitNow QR', label: 'DuitNow QR', icon: Smartphone },
  { id: 'FPX Online Banking', label: 'FPX Banking', icon: ShieldCheck },
  { id: 'Card (Sandbox)', label: 'Debit / Credit', icon: CreditCard },
];

export const SimulatedCheckoutModal: React.FC<Props> = ({ intent, onClose, onSimulatedSuccess }) => {
  const [amountRm, setAmountRm] = useState<number>(intent?.amountRm ?? 20);
  const [method, setMethod] = useState<string>('DuitNow QR');
  const [processing, setProcessing] = useState(false);
  const [done, setDone] = useState(false);

  React.useEffect(() => {
    if (intent) {
      setAmountRm(intent.amountRm || 20);
      setDone(false);
      setProcessing(false);
    }
  }, [intent]);

  if (!intent) return null;

  const usd = (amountRm / 4.45).toFixed(2);
  const sponsorBonusRm = Math.round(amountRm * 0.25);

  const handlePay = () => {
    setProcessing(true);
    setTimeout(() => {
      setProcessing(false);
      setDone(true);
      onSimulatedSuccess(amountRm, method, intent);
    }, 650);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 p-4 backdrop-blur-sm">
      <div className="relative w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl border border-slate-200">
        <button
          onClick={onClose}
          className="absolute right-4 top-4 rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          aria-label="Close checkout"
        >
          <X className="h-5 w-5" />
        </button>

        {done ? (
          <div className="py-4 text-center">
            <div className="mx-auto mb-3 flex h-14 w-14 items-center justify-center rounded-full bg-brand-100 text-brand-700">
              <CheckCircle2 className="h-8 w-8" />
            </div>
            <h3 className="text-xl font-bold text-slate-900">Simulated Pledge Complete!</h3>
            <p className="mt-2 text-sm text-slate-600">
              <strong>RM {amountRm}</strong> (${usd}) + <strong>RM {sponsorBonusRm}</strong> matched sponsor bonus
              pledged to <strong>{intent.petName}</strong> via {method}.
            </p>
            <div className="mt-3 rounded-xl bg-amber-50 border border-amber-200 px-3 py-2 text-xs text-amber-800">
              Sandbox demo only — no real money was charged. In production, funds settle directly to PetFinder.my / verified shelter escrow.
            </div>
            {intent.source === 'studio_card' && (
              <p className="mt-3 text-sm font-semibold text-brand-700 flex items-center justify-center gap-1.5">
                <Sparkles className="h-4 w-4" /> Your HD Supporter Card is now unlocked for download!
              </p>
            )}
            <button onClick={onClose} className="btn-primary mt-5 w-full">
              Return to App
            </button>
          </div>
        ) : (
          <>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-bold text-amber-800">
              SIMULATED CHECKOUT • NO REAL CHARGE
            </div>
            <h3 className="mt-2 text-xl font-bold text-slate-900">Complete Your FurFund Pledge</h3>
            <p className="mt-1 text-sm text-slate-600">{intent.description}</p>

            <div className="mt-4">
              <div className="label-text">Select Amount (MYR)</div>
              <div className="grid grid-cols-4 gap-2">
                {AMOUNTS_RM.map((amt) => (
                  <button
                    key={amt}
                    onClick={() => setAmountRm(amt)}
                    className={`rounded-xl border py-2 text-sm font-bold transition ${
                      amountRm === amt
                        ? 'border-brand-600 bg-brand-50 text-brand-800 ring-2 ring-brand-500/20'
                        : 'border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    RM {amt}
                  </button>
                ))}
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                ≈ ${usd} USD · Verified session qualifies for <strong>+RM {sponsorBonusRm}</strong> simulated sponsor match
              </p>
            </div>

            <div className="mt-4">
              <div className="label-text">Payment Rail (Simulated)</div>
              <div className="grid grid-cols-3 gap-2">
                {METHODS.map(({ id, label, icon: Icon }) => (
                  <button
                    key={id}
                    onClick={() => setMethod(id)}
                    className={`flex flex-col items-center gap-1 rounded-xl border p-2.5 text-xs font-semibold transition ${
                      method === id
                        ? 'border-brand-600 bg-brand-50 text-brand-800'
                        : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 rounded-xl bg-slate-50 border border-slate-200 p-3 text-xs text-slate-600 space-y-1">
              <div className="flex justify-between">
                <span>Pledge to {intent.petName}</span>
                <span className="font-semibold text-slate-900">RM {amountRm}.00</span>
              </div>
              <div className="flex justify-between">
                <span>Sponsor match (Anti-Abuse verified)</span>
                <span className="font-semibold text-brand-700">+RM {sponsorBonusRm}.00</span>
              </div>
              <div className="flex justify-between border-t border-slate-200 pt-1 font-bold text-slate-900">
                <span>Total Impact</span>
                <span>RM {amountRm + sponsorBonusRm}.00</span>
              </div>
            </div>

            <button
              onClick={handlePay}
              disabled={processing}
              className="btn-warm mt-5 w-full py-3 text-sm"
            >
              {processing ? 'Processing simulated pledge…' : `Confirm Simulated Pledge (RM ${amountRm})`}
            </button>
          </>
        )}
      </div>
    </div>
  );
};
