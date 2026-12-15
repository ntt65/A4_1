import { useEffect, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

interface FormulaTooltipProps {
  label: string;
  formula: ReactNode;
  steps?: string;
  result: string;
  accent?: 'emerald' | 'sky';
  className?: string;
  children: ReactNode;
}

interface AnchorRect {
  top: number;
  bottom: number;
  left: number;
  width: number;
}

const VIEWPORT_MARGIN = 12;

export function MathFrac({ num, den }: { num: ReactNode; den: ReactNode }) {
  return (
    <span className="mx-0.5 inline-flex flex-col items-center align-middle leading-none">
      <span className="border-b border-slate-400/80 px-1.5 pb-0.5 text-[11px]">{num}</span>
      <span className="px-1.5 pt-0.5 text-[11px]">{den}</span>
    </span>
  );
}

export function MathParen({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center">
      <span className="text-lg font-light leading-none text-slate-400">(</span>
      {children}
      <span className="text-lg font-light leading-none text-slate-400">)</span>
    </span>
  );
}

export function FormulaTooltip({
  label,
  formula,
  steps,
  result,
  accent = 'emerald',
  className = '',
  children,
}: FormulaTooltipProps) {
  const [anchor, setAnchor] = useState<AnchorRect | null>(null);

  const openFromEl = (el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    setAnchor({
      top: rect.top,
      bottom: rect.bottom,
      left: rect.left,
      width: rect.width,
    });
  };

  useEffect(() => {
    if (!anchor) return;
    const close = () => setAnchor(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    window.addEventListener('scroll', close, true);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('scroll', close, true);
      window.removeEventListener('keydown', onKey);
    };
  }, [anchor]);

  const accentBorder =
    accent === 'sky' ? 'border-sky-400/45' : 'border-emerald-400/45';
  const accentLabel = accent === 'sky' ? 'text-sky-400' : 'text-emerald-400';
  const accentResult = accent === 'sky' ? 'text-sky-300' : 'text-emerald-300';
  const triggerUnderline =
    accent === 'sky'
      ? 'decoration-sky-400/55 hover:bg-sky-500/15'
      : 'decoration-emerald-400/55 hover:bg-emerald-500/15';

  const geometry = (() => {
    if (!anchor || typeof window === 'undefined') return null;
    const vw = window.innerWidth;
    const maxWidth = Math.min(380, vw - VIEWPORT_MARGIN * 2);
    const centerX = anchor.left + anchor.width / 2;
    const left = Math.max(
      VIEWPORT_MARGIN,
      Math.min(centerX - maxWidth / 2, vw - maxWidth - VIEWPORT_MARGIN)
    );
    const placeAbove = anchor.top > 150;
    const top = placeAbove ? anchor.top - 9 : anchor.bottom + 9;
    const arrowLeft = Math.max(16, Math.min(centerX - left, maxWidth - 16));
    return { left, top, maxWidth, placeAbove, arrowLeft };
  })();

  return (
    <>
      <span
        tabIndex={0}
        onMouseEnter={(e) => openFromEl(e.currentTarget)}
        onMouseLeave={() => setAnchor(null)}
        onFocus={(e) => openFromEl(e.currentTarget)}
        onBlur={() => setAnchor(null)}
        className={`cursor-help rounded-sm underline decoration-dotted underline-offset-4 transition-colors focus-visible:outline-1 focus-visible:outline-sky-400 ${triggerUnderline} ${className}`}
      >
        {children}
      </span>

      {anchor && geometry && typeof document !== 'undefined'
        ? createPortal(
            <div
              role="tooltip"
              style={{
                position: 'fixed',
                left: `${geometry.left}px`,
                top: `${geometry.top}px`,
                width: `${geometry.maxWidth}px`,
                transform: geometry.placeAbove ? 'translateY(-100%)' : 'none',
                zIndex: 70,
              }}
              className={`pointer-events-none rounded-lg border ${accentBorder} bg-[#0A1120]/98 px-3 py-2.5 text-left shadow-2xl shadow-black/80 backdrop-blur-md`}
            >
              <div
                aria-hidden="true"
                style={{ left: `${geometry.arrowLeft}px` }}
                className={`absolute h-2 w-2 -translate-x-1/2 rotate-45 ${accentBorder} bg-[#0A1120] ${
                  geometry.placeAbove
                    ? '-bottom-[4.5px] border-r border-b'
                    : '-top-[4.5px] border-l border-t'
                }`}
              />

              <div className={`font-mono text-[10px] font-semibold ${accentLabel}`}>
                {label}
              </div>

              <div className="mt-1.5 flex flex-wrap items-center gap-1 font-mono text-xs text-slate-100 tabular-nums">
                {formula}
              </div>

              {steps && (
                <div className="mt-1 font-mono text-[11px] leading-relaxed text-slate-400 tabular-nums break-words">
                  {steps}
                </div>
              )}

              <div className={`mt-1 font-mono text-xs font-bold tabular-nums ${accentResult}`}>
                {result}
              </div>
            </div>,
            document.body
          )
        : null}
    </>
  );
}
