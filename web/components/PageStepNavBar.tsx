import { ArrowLeft, ArrowRight } from 'lucide-react';
import { PAGE_REGISTRY, type NavigatePageFn, type PageId } from '../data/navigationData';

interface PageStepNavBarProps {
  activePage: PageId;
  onNavigate: NavigatePageFn;
}

export function PageStepNavBar({ activePage, onNavigate }: PageStepNavBarProps) {
  const currentIndex = PAGE_REGISTRY.findIndex((p) => p.id === activePage);
  const current = PAGE_REGISTRY[currentIndex] ?? PAGE_REGISTRY[0];
  const prevPage = currentIndex > 0 ? PAGE_REGISTRY[currentIndex - 1] : null;
  const nextPage =
    currentIndex >= 0 && currentIndex < PAGE_REGISTRY.length - 1
      ? PAGE_REGISTRY[currentIndex + 1]
      : null;

  return (
    <nav
      aria-label="이전 및 다음 페이지 이동"
      className="border-t border-slate-800/80 bg-[#080D18] py-7"
    >
      <div className={`mx-auto ${current.maxWidthClass} px-6`}>
        <div className="grid grid-cols-1 items-stretch gap-3 sm:grid-cols-12">
          {/* Previous Page */}
          <div className="sm:col-span-5">
            {prevPage ? (
              <button
                type="button"
                onClick={() => onNavigate(prevPage.id)}
                className="group flex h-full w-full items-center gap-3 rounded-xl border border-slate-800 bg-[#0E1525] px-4 py-3 text-left transition-colors hover:border-sky-500/50 hover:bg-[#121B30] cursor-pointer"
              >
                <ArrowLeft
                  className="h-4 w-4 shrink-0 text-slate-400 transition-transform group-hover:-translate-x-0.5 group-hover:text-sky-300"
                  aria-hidden="true"
                />
                <div className="min-w-0">
                  <div className="font-mono text-[11px] text-slate-400">
                    이전 · {prevPage.order} {prevPage.phaseLabel}
                  </div>
                  <div className="mt-0.5 text-sm font-semibold text-slate-100 group-hover:text-sky-200 transition-colors">
                    {prevPage.label}
                  </div>
                  <p className="mt-0.5 truncate text-[11px] text-slate-400">{prevPage.highlights}</p>
                </div>
              </button>
            ) : (
              <div className="flex h-full items-center rounded-xl border border-slate-800/50 bg-[#0B101D] px-4 py-3 text-xs text-slate-500 break-keep">
                첫 페이지입니다. 오른쪽 로드맵 또는 다음 버튼으로 순서대로 탐색하세요.
              </div>
            )}
          </div>

          {/* Center Current Step Indicator */}
          <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800/70 bg-[#0B1120] px-3 py-2.5 text-center sm:col-span-2">
            <div className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
              {current.order} / 0{PAGE_REGISTRY.length}
            </div>
            <div className="mt-0.5 text-[11px] font-medium text-slate-300 whitespace-nowrap">
              {current.phaseLabel}
            </div>
          </div>

          {/* Next Page */}
          <div className="sm:col-span-5">
            {nextPage ? (
              <button
                type="button"
                onClick={() => onNavigate(nextPage.id)}
                className="group flex h-full w-full items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0E1525] px-4 py-3 text-right transition-colors hover:border-sky-500/50 hover:bg-[#121B30] cursor-pointer"
              >
                <div className="min-w-0 flex-1">
                  <div className="font-mono text-[11px] text-slate-400">
                    다음 · {nextPage.order} {nextPage.phaseLabel}
                  </div>
                  <div className="mt-0.5 text-sm font-semibold text-slate-100 group-hover:text-sky-200 transition-colors">
                    {nextPage.label}
                  </div>
                  <p className="mt-0.5 truncate text-[11px] text-slate-400">{nextPage.highlights}</p>
                </div>
                <ArrowRight
                  className="h-4 w-4 shrink-0 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:text-sky-300"
                  aria-hidden="true"
                />
              </button>
            ) : (
              <button
                type="button"
                onClick={() => onNavigate('overview')}
                className="group flex h-full w-full items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0E1525] px-4 py-3 text-right transition-colors hover:border-emerald-500/50 hover:bg-[#121B30] cursor-pointer"
              >
                <div className="min-w-0 flex-1">
                  <div className="font-mono text-[11px] text-emerald-400">
                    학습 완료 · 처음으로
                  </div>
                  <div className="mt-0.5 text-sm font-semibold text-slate-100 group-hover:text-emerald-200 transition-colors">
                    01. 개요 허브로 돌아가기
                  </div>
                  <p className="mt-0.5 truncate text-[11px] text-slate-400">
                    전체 {PAGE_REGISTRY.length - 1}단계 로드맵 및 핵심 지표 요약
                  </p>
                </div>
                <ArrowRight
                  className="h-4 w-4 shrink-0 text-emerald-400 transition-transform group-hover:translate-x-0.5"
                  aria-hidden="true"
                />
              </button>
            )}
          </div>
        </div>
      </div>
    </nav>
  );
}
