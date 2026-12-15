import { ArrowUpRight } from 'lucide-react';
import { GITHUB_REPO_URL } from '../data/projectData';

export type AppViewMode = 'portfolio' | 'graph';

interface NavbarProps {
  activeView: AppViewMode;
  onNavigatePortfolio: (sectionId?: string) => void;
  onOpenGraph: () => void;
}

const PORTFOLIO_LINKS: { id: string; label: string }[] = [
  { id: 'overview', label: '개요' },
  { id: 'insights', label: '아키텍처' },
  { id: 'simulator', label: '시뮬레이터' },
  { id: 'benchmarks', label: '실측 지표' },
  { id: 'engineering', label: '심화 설계' },
];

export function Navbar({ activeView, onNavigatePortfolio, onOpenGraph }: NavbarProps) {
  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#090E1A]/90 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-[1200px] items-center justify-between gap-8 px-6">
        <a
          href="#overview"
          onClick={(e) => {
            e.preventDefault();
            onNavigatePortfolio('overview');
          }}
          className="whitespace-nowrap shrink-0 text-base font-bold tracking-tight text-slate-100 hover:text-sky-400 transition-colors"
        >
          A4-1 NLP Lab
        </a>

        <nav
          aria-label="주요 섹션 이동"
          className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-400"
        >
          {PORTFOLIO_LINKS.map((link) => (
            <a
              key={link.id}
              href={`#${link.id}`}
              onClick={(e) => {
                e.preventDefault();
                onNavigatePortfolio(link.id);
              }}
              className="whitespace-nowrap shrink-0 hover:text-slate-100 hover:underline underline-offset-4 decoration-sky-400/70 transition-colors"
            >
              {link.label}
            </a>
          ))}

          <span aria-hidden="true" className="h-3.5 w-px bg-slate-800 shrink-0" />

          <button
            type="button"
            onClick={onOpenGraph}
            aria-current={activeView === 'graph' ? 'page' : undefined}
            className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer underline-offset-4 ${
              activeView === 'graph'
                ? 'text-sky-300 font-semibold underline decoration-sky-400 decoration-2'
                : 'text-sky-400/90 hover:text-sky-300 hover:underline decoration-sky-400/70'
            }`}
          >
            노드 그래프
          </button>
        </nav>

        <div className="flex items-center gap-4 shrink-0">
          <button
            type="button"
            onClick={activeView === 'graph' ? () => onNavigatePortfolio('overview') : onOpenGraph}
            className="md:hidden whitespace-nowrap shrink-0 text-xs font-semibold text-sky-400 hover:text-sky-300 transition-colors cursor-pointer"
          >
            {activeView === 'graph' ? '포트폴리오' : '노드 그래프'}
          </button>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 transition-colors"
          >
            <span>GitHub 저장소</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      </div>
    </header>
  );
}
