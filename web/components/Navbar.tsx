import { useState } from 'react';
import { ArrowUpRight, Menu, X } from 'lucide-react';
import { GITHUB_REPO_URL } from '../data/projectData';
import { PAGE_MAP, PAGE_REGISTRY, type NavigatePageFn, type PageId } from '../data/navigationData';

interface NavbarProps {
  activePage: PageId;
  onNavigate: NavigatePageFn;
}

export function Navbar({ activePage, onNavigate }: NavbarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const currentMeta = PAGE_MAP[activePage];

  const handleSelectPage = (pageId: PageId) => {
    setMobileMenuOpen(false);
    onNavigate(pageId);
  };

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#090E1A]/95 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-[1360px] items-center justify-between gap-4 px-4 xl:gap-8 xl:px-6">
        {/* Zone 1: Brand Wordmark (single line) */}
        <a
          href="#overview"
          onClick={(e) => {
            e.preventDefault();
            handleSelectPage('overview');
          }}
          className="whitespace-nowrap shrink-0 text-base font-bold tracking-tight text-slate-100 hover:text-sky-400 transition-colors"
        >
          A4-1 NLP Lab
        </a>

        {/* Zone 2: 8 Independent Page Links (1-row on xl 1280px+, drawer below xl) */}
        <nav
          aria-label="8개 독립 페이지 이동"
          className="hidden xl:flex items-center gap-4 text-[13px] font-medium text-slate-400 2xl:gap-5"
        >
          {PAGE_REGISTRY.map((page) => {
            const isActive = page.id === activePage;
            return (
              <a
                key={page.id}
                href={page.hash}
                aria-current={isActive ? 'page' : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  handleSelectPage(page.id);
                }}
                className={`whitespace-nowrap shrink-0 py-1 underline-offset-[6px] transition-colors ${
                  isActive
                    ? 'font-semibold text-sky-300 underline decoration-sky-400 decoration-2'
                    : 'text-slate-300/90 hover:text-white hover:underline decoration-slate-500'
                }`}
              >
                {page.label}
              </a>
            );
          })}
        </nav>

        {/* Zone 3: Mobile/Tablet Page Drawer Trigger (<1280px) + Primary GitHub CTA */}
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-page-drawer"
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700/90 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-sky-500/50 hover:text-sky-200 transition-colors cursor-pointer xl:hidden"
          >
            <span className="font-mono text-[11px] text-sky-400">{currentMeta.order}</span>
            <span>{currentMeta.label}</span>
            {mobileMenuOpen ? (
              <X className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
            ) : (
              <Menu className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
            )}
          </button>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="GitHub 저장소 열기"
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 transition-colors xl:px-4 xl:py-2"
          >
            <span className="hidden xl:inline">GitHub 저장소</span>
            <span className="xl:hidden">GitHub</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      </div>

      {/* Tablet / Mobile 8-Page Drawer (< 1280px) */}
      {mobileMenuOpen && (
        <div
          id="mobile-page-drawer"
          className="border-t border-slate-800 bg-[#0B1120] px-4 py-3 xl:hidden"
        >
          <div className="mx-auto max-w-[1360px] grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {PAGE_REGISTRY.map((page) => {
              const isActive = page.id === activePage;
              return (
                <button
                  key={page.id}
                  type="button"
                  aria-current={isActive ? 'page' : undefined}
                  onClick={() => handleSelectPage(page.id)}
                  className={`flex items-center justify-between gap-3 rounded-lg border px-3.5 py-2.5 text-left transition-colors cursor-pointer ${
                    isActive
                      ? 'border-sky-500/60 bg-sky-500/15 text-sky-200'
                      : 'border-slate-800/90 bg-[#111827] text-slate-200 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span
                      className={`font-mono text-xs font-semibold tabular-nums ${
                        isActive ? 'text-sky-300' : 'text-slate-500'
                      }`}
                    >
                      {page.order}
                    </span>
                    <span className="text-xs font-semibold whitespace-nowrap">{page.label}</span>
                  </div>
                  <span className="text-[11px] text-slate-400 whitespace-nowrap">
                    {page.phaseLabel}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
}
