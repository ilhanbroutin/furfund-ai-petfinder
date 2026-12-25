import React, { useState } from 'react';
import { Check, CreditCard, ShieldCheck, Smartphone, X } from 'lucide-react';
import { DonationIntent } from '../types';

interface Props {
  intent: DonationIntent | null;
  onClose: () => void;
  onSimulatedSuccess: (amountRm: number, method: string, intent: DonationIntent) => void;
}

const AMOUNTS_RM = [10, 20, 45, 100];
const METHODS = [
  { id: 'DuitNow QR', label: 'DuitNow QR', icon: Smartphone },
  { id: 'FPX Online Banking', label: 'FPX banking', icon: ShieldCheck },
  { id: 'Card (Sandbox)', label: 'Debit or credit', icon: CreditCard },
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
    }, 600);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/50 p-4 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
    >
      <div className="relative w-full max-w-md bg-paper border border-rule p-6 shadow-xl rounded-md">
        <button
          onClick={onClose}
          className="absolute right-4 top-4 p-1.5 text-muted hover:text-ink"
          aria-label="Close checkout"
        >
          <X className="h-5 w-5" />
        </button>

        {done ? (
          <div className="py-3 space-y-4">
            <div className="inline-flex h-11 w-11 items-center justify-center rounded-md bg-forest-soft text-forest">
              <Check className="h-6 w-6" />
            </div>
            <h3 className="text-2xl font-bold text-ink">Test donation recorded</h3>
            <p className="text-sm text-muted leading-relaxed">
              RM {amountRm} (${usd}) plus a RM {sponsorBonusRm} simulated sponsor match logged for{' '}
              <strong className="text-ink">{intent.petName}</strong> via {method}.
            </p>
            <p className="border-l-4 border-marigold bg-marigold-soft/45 px-3 py-2 text-xs text-ink">
              Sandbox mode only. No money was charged. Live deployment connects directly to PetFinder.my&apos;s payment gateway.
            </p>
            {intent.source === 'studio_card' && (
              <p className="text-sm font-semibold text-cobalt">
                Your clean 1080×1350 HD supporter card is ready to download.
              </p>
            )}
            <button onClick={onClose} className="btn-cobalt w-full py-2.5">
              Done
            </button>
          </div>
        ) : (
          <div className="space-y-5">
            <div>
              <span className="text-xs font-semibold text-marigold block">Sandbox checkout, no real charge</span>
              <h3 className="text-2xl font-bold text-ink mt-1">Complete test donation</h3>
              <p className="mt-1 text-sm text-muted">{intent.description}</p>
            </div>

            <div>
              <span className="field-label">Amount (MYR)</span>
              <div className="grid grid-cols-4 gap-2">
                {AMOUNTS_RM.map((amt) => (
                  <button
                    key={amt}
                    onClick={() => setAmountRm(amt)}
                    className={`rounded-md border py-2 text-sm font-semibold tabular transition-colors ${
                      amountRm === amt
                        ? 'border-cobalt bg-cobalt-soft text-cobalt'
                        : 'border-rule text-ink hover:bg-tint'
                    }`}
                  >
                    RM {amt}
                  </button>
                ))}
              </div>
              <p className="mt-1.5 text-xs text-muted tabular">
                About ${usd} USD. Verified session adds RM {sponsorBonusRm} from the test sponsor pool.
              </p>
            </div>

            <div>
              <span className="field-label">Payment method (simulated)</span>
              <div className="grid grid-cols-3 gap-2">
                {METHODS.map(({ id, label, icon: Icon }) => (
                  <button
                    key={id}
                    onClick={() => setMethod(id)}
                    className={`flex flex-col items-center gap-1.5 rounded-md border p-2.5 text-xs font-medium transition-colors ${
                      method === id
                        ? 'border-cobalt bg-cobalt-soft text-cobalt'
                        : 'border-rule text-muted hover:text-ink hover:bg-tint'
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="border-t border-b border-rule py-3 text-xs space-y-1.5">
              <div className="flex justify-between">
                <span className="text-muted">Pledge to {intent.petName}</span>
                <span className="font-semibold text-ink tabular">RM {amountRm}.00</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted">Sponsor match (verified)</span>
                <span className="font-semibold text-cobalt tabular">+RM {sponsorBonusRm}.00</span>
              </div>
              <div className="flex justify-between pt-1 text-sm font-bold text-ink">
                <span>Total impact</span>
                <span className="tabular">RM {amountRm + sponsorBonusRm}.00</span>
              </div>
            </div>

            <button
              onClick={handlePay}
              disabled={processing}
              className="btn-marigold w-full py-3"
            >
              {processing ? 'Recording test donation' : `Complete test donation (RM ${amountRm})`}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
