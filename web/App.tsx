import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { Navbar } from './components/Navbar';
import { PageStepNavBar } from './components/PageStepNavBar';
import { HeroSection } from './components/HeroSection';
import { InsightsSection } from './components/InsightsSection';
import { MathPrinciplesSection } from './components/MathPrinciplesSection';
import { PipelineSimulator } from './components/PipelineSimulator';
import { BenchmarksSection } from './components/BenchmarksSection';
import { EngineeringDeepDiveSection } from './components/EngineeringDeepDiveSection';
import { NodeGraphExplorer } from './components/NodeGraphExplorer';
import { CodeReviewExplorer } from './components/CodeReviewExplorer';
import { GITHUB_REPO_URL, PPT_PDF_URL, QNA_DOC_URL } from './data/projectData';
import {
  buildLocationHash,
  parseLocationHash,
  type DeepLinkIntent,
  type NavigatePageFn,
  type PageId,
  type PageSubTarget,
} from './data/navigationData';

export default function App() {
  const initialRouteRef = useRef(parseLocationHash(window.location.hash));
  const intentNonceRef = useRef(initialRouteRef.current.subTarget ? 1 : 0);

  const [activePage, setActivePage] = useState<PageId>(initialRouteRef.current.page);
  const [visitedPages, setVisitedPages] = useState<Set<PageId>>(
    () => new Set([initialRouteRef.current.page])
  );
  const [deepLinkIntent, setDeepLinkIntent] = useState<DeepLinkIntent | null>(() =>
    initialRouteRef.current.subTarget
      ? {
          page: initialRouteRef.current.page,
          subTarget: initialRouteRef.current.subTarget,
          nonce: 1,
        }
      : null
  );

  // Sync browser Back/Forward & direct URL hash edits
  useEffect(() => {
    const syncFromLocation = () => {
      const parsed = parseLocationHash(window.location.hash);
      setActivePage(parsed.page);
      setVisitedPages((prev) => {
        if (prev.has(parsed.page)) return prev;
        const next = new Set(prev);
        next.add(parsed.page);
        return next;
      });
      if (parsed.subTarget) {
        intentNonceRef.current += 1;
        setDeepLinkIntent({
          page: parsed.page,
          subTarget: parsed.subTarget,
          nonce: intentNonceRef.current,
        });
      }
    };

    window.addEventListener('hashchange', syncFromLocation);
    window.addEventListener('popstate', syncFromLocation);
    return () => {
      window.removeEventListener('hashchange', syncFromLocation);
      window.removeEventListener('popstate', syncFromLocation);
    };
  }, []);

  const handleNavigate: NavigatePageFn = useCallback((page: PageId, subTarget?: PageSubTarget) => {
    setActivePage(page);
    setVisitedPages((prev) => {
      if (prev.has(page)) return prev;
      const next = new Set(prev);
      next.add(page);
      return next;
    });

    if (subTarget) {
      intentNonceRef.current += 1;
      setDeepLinkIntent({
        page,
        subTarget,
        nonce: intentNonceRef.current,
      });
    }

    const nextHash = buildLocationHash(page, subTarget);
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, '', nextHash);
    }

    // Benchmarks deep-link handles its own smooth scroll to the targeted card
    if (!(page === 'benchmarks' && subTarget)) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, []);

  return (
    <div className="min-h-screen bg-[#090E1A] text-slate-100 flex flex-col">
      <Navbar activePage={activePage} onNavigate={handleNavigate} />

      {/* Persistent Page Shell: lazy-mounts each page on first visit and hides inactive pages via CSS hidden to preserve all interactive states */}
      <main className="flex-1 min-h-[calc(100vh-4rem)]">
        {visitedPages.has('overview') && (
          <div className={activePage === 'overview' ? 'block' : 'hidden'} aria-hidden={activePage !== 'overview'}>
            <HeroSection onNavigate={handleNavigate} />
          </div>
        )}

        {visitedPages.has('architecture') && (
          <div className={activePage === 'architecture' ? 'block' : 'hidden'} aria-hidden={activePage !== 'architecture'}>
            <InsightsSection onNavigate={handleNavigate} />
          </div>
        )}

        {visitedPages.has('math') && (
          <div className={activePage === 'math' ? 'block' : 'hidden'} aria-hidden={activePage !== 'math'}>
            <MathPrinciplesSection onNavigate={handleNavigate} />
          </div>
        )}

        {visitedPages.has('simulator') && (
          <div className={activePage === 'simulator' ? 'block' : 'hidden'} aria-hidden={activePage !== 'simulator'}>
            <PipelineSimulator onNavigate={handleNavigate} />
          </div>
        )}

        {visitedPages.has('node-graph') && (
          <div className={activePage === 'node-graph' ? 'block' : 'hidden'} aria-hidden={activePage !== 'node-graph'}>
            <NodeGraphExplorer onNavigate={handleNavigate} deepLinkIntent={deepLinkIntent} />
          </div>
        )}

        {visitedPages.has('code-review') && (
          <div className={activePage === 'code-review' ? 'block' : 'hidden'} aria-hidden={activePage !== 'code-review'}>
            <CodeReviewExplorer onNavigate={handleNavigate} deepLinkIntent={deepLinkIntent} />
          </div>
        )}

        {visitedPages.has('benchmarks') && (
          <div className={activePage === 'benchmarks' ? 'block' : 'hidden'} aria-hidden={activePage !== 'benchmarks'}>
            <BenchmarksSection onNavigate={handleNavigate} deepLinkIntent={deepLinkIntent} />
          </div>
        )}

        {visitedPages.has('engineering') && (
          <div className={activePage === 'engineering' ? 'block' : 'hidden'} aria-hidden={activePage !== 'engineering'}>
            <EngineeringDeepDiveSection onNavigate={handleNavigate} deepLinkIntent={deepLinkIntent} />
          </div>
        )}
      </main>

      <PageStepNavBar activePage={activePage} onNavigate={handleNavigate} />

      <footer className="border-t border-slate-800/80 bg-[#070B14] py-9">
        <div className="mx-auto flex max-w-[1280px] flex-col items-start justify-between gap-4 px-6 text-xs text-slate-400 sm:flex-row sm:items-center">
          <div className="break-keep">
            <span className="font-semibold text-slate-200">A4-1 문서 검색 및 분류 시스템</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span>Python · NumPy · Smooth TF-IDF · L2 Cosine Search · BM25 &amp; Inverted Index</span>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <button
              type="button"
              onClick={() => handleNavigate('overview')}
              className={`transition-colors cursor-pointer whitespace-nowrap ${
                activePage === 'overview' ? 'text-sky-300 font-medium' : 'hover:text-sky-300'
              }`}
            >
              01 개요
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('math')}
              className={`transition-colors cursor-pointer whitespace-nowrap ${
                activePage === 'math' ? 'text-sky-300 font-medium' : 'hover:text-sky-300'
              }`}
            >
              03 수학 원리
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('simulator')}
              className={`transition-colors cursor-pointer whitespace-nowrap ${
                activePage === 'simulator' ? 'text-sky-300 font-medium' : 'hover:text-sky-300'
              }`}
            >
              04 시뮬레이터
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('code-review')}
              className={`transition-colors cursor-pointer whitespace-nowrap ${
                activePage === 'code-review' ? 'text-emerald-300 font-medium' : 'hover:text-emerald-300'
              }`}
            >
              06 코드 리뷰
            </button>
            <a
              href={PPT_PDF_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors whitespace-nowrap"
            >
              <span>설계 리뷰 PDF (17p)</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
            <a
              href={QNA_DOC_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors whitespace-nowrap"
            >
              <span>학습 Q&amp;A 문서</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors whitespace-nowrap"
            >
              <span>GitHub 저장소</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
