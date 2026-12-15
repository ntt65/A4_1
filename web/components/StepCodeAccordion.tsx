import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, ChevronDown, Code2, Copy, Eye } from 'lucide-react';
import type { VariableInspectorData } from '../utils/stepVariableInspector';

export interface CodeVariant {
  id: 'custom' | 'library';
  label: string;
  source: string;
  libraries: string;
  code: string;
  note: string;
}

interface StepCodeAccordionProps {
  stepId: string;
  phase: 1 | 2;
  librariesSummary: string;
  isOpen: boolean;
  onToggle: () => void;
  variants: [CodeVariant, CodeVariant];
  inspectors: Record<string, VariableInspectorData>;
}

interface ActivePopoverState {
  key: string;
  data: VariableInspectorData;
  anchorRect: {
    top: number;
    bottom: number;
    left: number;
    width: number;
  };
}

interface CodeSegment {
  text: string;
  inspectorKey?: string;
}

const POPOVER_WIDTH = 420;
const VIEWPORT_MARGIN = 12;

export function StepCodeAccordion({
  stepId,
  phase,
  librariesSummary,
  isOpen,
  onToggle,
  variants,
  inspectors,
}: StepCodeAccordionProps) {
  const [activeTab, setActiveTab] = useState<'custom' | 'library'>('custom');
  const [copied, setCopied] = useState(false);
  const [popover, setPopover] = useState<ActivePopoverState | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const activeVariant = variants.find((v) => v.id === activeTab) ?? variants[0];
  const accentText = phase === 1 ? 'text-emerald-400' : 'text-sky-400';
  const accentTabActive =
    phase === 1
      ? 'bg-emerald-500/20 text-emerald-300'
      : 'bg-sky-500/20 text-sky-300';
  const accentBorderOpen =
    phase === 1 ? 'border-emerald-500/35' : 'border-sky-500/35';

  const clearCloseTimer = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const scheduleClose = () => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setPopover(null);
    }, 150);
  };

  const openPopoverForElement = (key: string, el: HTMLElement) => {
    const data = inspectors[key];
    if (!data) return;
    clearCloseTimer();
    const rect = el.getBoundingClientRect();
    setPopover({
      key,
      data,
      anchorRect: {
        top: rect.top,
        bottom: rect.bottom,
        left: rect.left,
        width: rect.width,
      },
    });
  };

  useEffect(() => {
    if (!isOpen) {
      setPopover(null);
    }
  }, [isOpen]);

  useEffect(() => {
    if (!popover) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPopover(null);
    };
    const handleScroll = () => setPopover(null);
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('scroll', handleScroll, true);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('scroll', handleScroll, true);
    };
  }, [popover]);

  useEffect(() => {
    return () => clearCloseTimer();
  }, []);

  // Keep popover data live if simulator values update while hovered
  const livePopoverData = popover ? inspectors[popover.key] ?? popover.data : null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeVariant.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const panelId = `step-code-panel-${stepId}`;
  const lines = activeVariant.code.split('\n');

  const popoverGeometry = (() => {
    if (!popover || typeof window === 'undefined') return null;
    const vw = window.innerWidth;
    const width = Math.min(POPOVER_WIDTH, vw - VIEWPORT_MARGIN * 2);
    const anchorCenterX = popover.anchorRect.left + popover.anchorRect.width / 2;
    const left = Math.max(
      VIEWPORT_MARGIN,
      Math.min(anchorCenterX - width / 2, vw - width - VIEWPORT_MARGIN)
    );
    const arrowLeft = Math.max(16, Math.min(anchorCenterX - left, width - 16));
    const placeAbove = popover.anchorRect.top > 300;
    const top = placeAbove ? popover.anchorRect.top - 10 : popover.anchorRect.bottom + 10;

    return { width, left, top, arrowLeft, placeAbove };
  })();

  return (
    <div
      className={`mt-4 overflow-hidden rounded-lg border bg-[#090E1A] transition-colors ${
        isOpen ? accentBorderOpen : 'border-slate-800/90 hover:border-slate-700'
      }`}
    >
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={isOpen}
        aria-controls={panelId}
        className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left transition-colors hover:bg-slate-900/50 focus-visible:outline-2 focus-visible:outline-sky-400"
      >
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 min-w-0">
          <Code2 className={`h-3.5 w-3.5 shrink-0 ${accentText}`} aria-hidden="true" />
          <span className="text-xs font-semibold text-slate-200">
            {isOpen ? '기술 라이브러리 코드 접기' : '사용된 기술 라이브러리 코드 보기'}
          </span>
          <span className="font-mono text-[11px] text-slate-500 truncate">
            {librariesSummary}
          </span>
        </div>

        <ChevronDown
          className={`h-4 w-4 shrink-0 text-slate-400 transition-transform duration-200 ${
            isOpen ? 'rotate-180 text-slate-200' : ''
          }`}
          aria-hidden="true"
        />
      </button>

      {isOpen && (
        <div id={panelId} className="border-t border-slate-800/90 bg-[#060A14]">
          {/* Sub-toolbar: Implementation vs Standard Library switch + Hover hint + Copy */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#0B1120] px-3.5 py-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <div
                role="tablist"
                aria-label="코드 구현 방식 전환"
                className="inline-flex rounded-md border border-slate-800 bg-[#060A14] p-0.5"
              >
                {variants.map((variant) => {
                  const selected = variant.id === activeVariant.id;
                  return (
                    <button
                      key={variant.id}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      onClick={() => {
                        setActiveTab(variant.id);
                        setCopied(false);
                        setPopover(null);
                      }}
                      className={`whitespace-nowrap rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                        selected
                          ? accentTabActive
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {variant.label}
                    </button>
                  );
                })}
              </div>

              <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                <Eye className={`h-3 w-3 ${accentText}`} aria-hidden="true" />
                <span>밑줄 변수·@ 위에 커서를 올리면 실시간 값 확인</span>
              </span>
            </div>

            <div className="flex items-center gap-3">
              <span className="hidden font-mono text-[11px] text-slate-500 lg:inline">
                {activeVariant.source} · {activeVariant.libraries}
              </span>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1 rounded border border-slate-800 bg-[#090E1A] px-2 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-700 hover:text-white transition-colors"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" aria-hidden="true" />
                    <span className="text-emerald-300">복사됨</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3 text-slate-400" aria-hidden="true" />
                    <span>복사</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Code Block */}
          <div className="overflow-x-auto px-3.5 py-3">
            <pre className="font-mono text-xs leading-relaxed text-slate-200 tabular-nums [tab-size:4]">
              <code>
                {lines.map((line, idx) => {
                  const { codePart, commentPart } = splitPythonInlineComment(line);
                  const segments = codePart ? tokenizeCodeWithInspectors(codePart, inspectors) : [];

                  return (
                    <div key={`${stepId}-${activeVariant.id}-l${idx}`} className="flex whitespace-pre">
                      <span
                        aria-hidden="true"
                        className="mr-4 inline-block w-5 shrink-0 select-none text-right text-slate-600"
                      >
                        {idx + 1}
                      </span>
                      <span>
                        {segments.map((seg, segIdx) => {
                          if (!seg.inspectorKey) {
                            return (
                              <span key={segIdx} className="text-slate-200">
                                {seg.text}
                              </span>
                            );
                          }
                          const isHovered = popover?.key === seg.inspectorKey;
                          const isOperator = seg.inspectorKey === '@';
                          return (
                            <span
                              key={segIdx}
                              role="button"
                              tabIndex={0}
                              aria-label={`${seg.text} 실시간 내부 값 보기`}
                              onMouseEnter={(e) =>
                                openPopoverForElement(seg.inspectorKey!, e.currentTarget)
                              }
                              onMouseLeave={scheduleClose}
                              onFocus={(e) =>
                                openPopoverForElement(seg.inspectorKey!, e.currentTarget)
                              }
                              onBlur={scheduleClose}
                              onClick={(e) =>
                                openPopoverForElement(seg.inspectorKey!, e.currentTarget)
                              }
                              className={`cursor-help rounded-sm transition-colors focus-visible:outline-1 focus-visible:outline-sky-400 ${
                                isOperator
                                  ? isHovered
                                    ? 'bg-amber-500/25 px-0.5 font-bold text-amber-200 underline decoration-amber-400 decoration-dotted underline-offset-4'
                                    : 'px-0.5 font-bold text-amber-300 underline decoration-amber-400/60 decoration-dotted underline-offset-4 hover:bg-amber-500/20'
                                  : phase === 1
                                  ? isHovered
                                    ? 'bg-emerald-500/20 text-emerald-200 underline decoration-emerald-400 decoration-dotted underline-offset-4'
                                    : 'text-emerald-200/95 underline decoration-emerald-400/50 decoration-dotted underline-offset-4 hover:bg-emerald-500/15'
                                  : isHovered
                                  ? 'bg-sky-500/20 text-sky-200 underline decoration-sky-400 decoration-dotted underline-offset-4'
                                  : 'text-sky-200/95 underline decoration-sky-400/50 decoration-dotted underline-offset-4 hover:bg-sky-500/15'
                              }`}
                            >
                              {seg.text}
                            </span>
                          );
                        })}
                        {commentPart && (
                          <span className="text-slate-400/85 italic">{commentPart}</span>
                        )}
                        {!codePart && !commentPart && ' '}
                      </span>
                    </div>
                  );
                })}
              </code>
            </pre>
          </div>

          {/* Footnote */}
          <div className="border-t border-slate-800/70 bg-[#090E1A]/80 px-3.5 py-2 text-[11px] leading-relaxed text-slate-400">
            <span className={`font-semibold ${accentText}`}>핵심 포인트: </span>
            {activeVariant.note}
          </div>
        </div>
      )}

      {/* Floating Variable Inspector Speech-Bubble Popover (Portal to avoid overflow clipping) */}
      {popover && livePopoverData && popoverGeometry && typeof document !== 'undefined'
        ? createPortal(
            <div
              role="tooltip"
              onMouseEnter={clearCloseTimer}
              onMouseLeave={scheduleClose}
              style={{
                position: 'fixed',
                left: `${popoverGeometry.left}px`,
                top: `${popoverGeometry.top}px`,
                width: `${popoverGeometry.width}px`,
                transform: popoverGeometry.placeAbove ? 'translateY(-100%)' : 'none',
                zIndex: 60,
              }}
              className="rounded-xl border border-sky-400/40 bg-[#0B1222]/98 text-left shadow-2xl shadow-black/80 backdrop-blur-md"
            >
              {/* Speech Bubble Pointer Arrow */}
              <div
                aria-hidden="true"
                style={{
                  left: `${popoverGeometry.arrowLeft}px`,
                }}
                className={`pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 rotate-45 border-sky-400/40 bg-[#0B1222] ${
                  popoverGeometry.placeAbove
                    ? '-bottom-[5px] border-r border-b'
                    : '-top-[5px] border-l border-t'
                }`}
              />

              {/* Header */}
              <div className="border-b border-slate-800/90 px-3.5 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs font-bold text-sky-300">
                    {livePopoverData.name}
                  </span>
                  <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-300 tabular-nums">
                    {livePopoverData.typeTag}
                  </span>
                </div>
                <div className="mt-1 text-xs font-semibold text-slate-100">
                  {livePopoverData.title}
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-300">
                  {livePopoverData.summary}
                </p>
              </div>

              {/* Live Value Rows */}
              <div className="max-h-[240px] space-y-1.5 overflow-y-auto px-3.5 py-2.5">
                {livePopoverData.rows.map((row, rIdx) => {
                  const toneClass =
                    row.tone === 'emerald'
                      ? 'text-emerald-300'
                      : row.tone === 'sky'
                      ? 'text-sky-300'
                      : row.tone === 'amber'
                      ? 'text-amber-300'
                      : row.tone === 'rose'
                      ? 'text-rose-300'
                      : row.tone === 'muted'
                      ? 'text-slate-400'
                      : 'text-slate-200';

                  return (
                    <div
                      key={rIdx}
                      className="rounded-md border border-slate-800/80 bg-[#070C17] px-2.5 py-1.5 font-mono text-[11px] leading-relaxed tabular-nums"
                    >
                      {row.label && (
                        <div className="text-[10px] font-semibold text-slate-400">
                          {row.label}
                        </div>
                      )}
                      <div className={`break-words ${toneClass}`}>{row.value}</div>
                    </div>
                  );
                })}
              </div>

              {livePopoverData.footer && (
                <div className="border-t border-slate-800/80 bg-[#070C17]/80 px-3.5 py-2 text-[10px] leading-relaxed text-slate-400 rounded-b-xl">
                  {livePopoverData.footer}
                </div>
              )}
            </div>,
            document.body
          )
        : null}
    </div>
  );
}

function splitPythonInlineComment(line: string): { codePart: string; commentPart: string } {
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\') {
      escaped = true;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      continue;
    }
    if (ch === '#' && !inSingle && !inDouble) {
      return {
        codePart: line.slice(0, i),
        commentPart: line.slice(i),
      };
    }
  }

  return { codePart: line, commentPart: '' };
}

function tokenizeCodeWithInspectors(
  codePart: string,
  inspectors: Record<string, VariableInspectorData>
): CodeSegment[] {
  const segments: CodeSegment[] = [];
  const pushPlain = (text: string) => {
    if (!text) return;
    const last = segments[segments.length - 1];
    if (last && !last.inspectorKey) {
      last.text += text;
    } else {
      segments.push({ text });
    }
  };

  let i = 0;
  const len = codePart.length;

  while (i < len) {
    const ch = codePart[i];

    // 1) Skip Python string literals (including r"...", f"...", u"...")
    if (
      ch === '"' ||
      ch === "'" ||
      ((ch === 'r' || ch === 'f' || ch === 'u' || ch === 'b') &&
        i + 1 < len &&
        (codePart[i + 1] === '"' || codePart[i + 1] === "'"))
    ) {
      const start = i;
      if (ch !== '"' && ch !== "'") i += 1;
      const quote = codePart[i];
      i += 1;
      let esc = false;
      while (i < len) {
        const c = codePart[i];
        i += 1;
        if (esc) {
          esc = false;
          continue;
        }
        if (c === '\\') {
          esc = true;
          continue;
        }
        if (c === quote) break;
      }
      pushPlain(codePart.slice(start, i));
      continue;
    }

    // 2) Matrix-vector dot product operator `@`
    if (ch === '@' && inspectors['@']) {
      segments.push({ text: '@', inspectorKey: '@' });
      i += 1;
      continue;
    }

    // 3) Identifier or dotted attribute chain (e.g., self.doc_vectors, vectorizer.idf_)
    if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      while (i < len && /[A-Za-z0-9_.]/.test(codePart[i])) {
        i += 1;
      }
      // Trim any trailing dot (not part of attribute)
      while (i > start && codePart[i - 1] === '.') {
        i -= 1;
      }
      const chain = codePart.slice(start, i);
      const parts = chain.split('.');

      // Find longest matching prefix in inspectors (e.g., self.doc_vectors before self)
      let matchedParts = 0;
      for (let k = parts.length; k >= 1; k--) {
        const candidate = parts.slice(0, k).join('.');
        if (inspectors[candidate]) {
          matchedParts = k;
          break;
        }
      }

      if (matchedParts > 0) {
        const matchedKey = parts.slice(0, matchedParts).join('.');
        segments.push({ text: matchedKey, inspectorKey: matchedKey });
        if (matchedParts < parts.length) {
          pushPlain(`.${parts.slice(matchedParts).join('.')}`);
        }
      } else {
        pushPlain(chain);
      }
      continue;
    }

    // 4) Any other punctuation / whitespace / digit
    pushPlain(ch);
    i += 1;
  }

  return segments;
}
