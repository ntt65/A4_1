import { useEffect, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { Navbar, type AppViewMode } from './components/Navbar';
import { HeroSection } from './components/HeroSection';
import { InsightsSection } from './components/InsightsSection';
import { PipelineSimulator } from './components/PipelineSimulator';
import { BenchmarksSection } from './components/BenchmarksSection';
import { EngineeringDeepDiveSection } from './components/EngineeringDeepDiveSection';
import { NodeGraphExplorer } from './components/NodeGraphExplorer';
import { GITHUB_REPO_URL, PPT_PDF_URL, QNA_DOC_URL } from './data/projectData';

export default function App() {
  const [activeView, setActiveView] = useState<AppViewMode>(() =>
    window.location.hash === '#node-graph' ? 'graph' : 'portfolio'
  );

  useEffect(() => {
    const onHashChange = () => {
      if (window.location.hash === '#node-graph') {
        setActiveView('graph');
      } else {
        setActiveView('portfolio');
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const handleOpenGraph = () => {
    setActiveView('graph');
    if (window.location.hash !== '#node-graph') {
      window.history.replaceState(null, '', '#node-graph');
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNavigatePortfolio = (sectionId?: string) => {
    const wasGraph = activeView === 'graph';
    setActiveView('portfolio');
    const targetHash = sectionId ? `#${sectionId}` : '#overview';
    window.history.replaceState(null, '', targetHash);

    const scrollTarget = () => {
      if (!sectionId || sectionId === 'overview') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        return;
      }
      const el = document.getElementById(sectionId);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth' });
      }
    };

    if (wasGraph) {
      window.requestAnimationFrame(() => window.requestAnimationFrame(scrollTarget));
    } else {
      scrollTarget();
    }
  };

  return (
    <div className="min-h-screen bg-[#090E1A] text-slate-100">
      <Navbar
        activeView={activeView}
        onNavigatePortfolio={handleNavigatePortfolio}
        onOpenGraph={handleOpenGraph}
      />

      <main>
        {activeView === 'graph' ? (
          <NodeGraphExplorer onBackToPortfolio={() => handleNavigatePortfolio('overview')} />
        ) : (
          <>
            <HeroSection />
            <InsightsSection />
            <PipelineSimulator />
            <BenchmarksSection />
            <EngineeringDeepDiveSection />
          </>
        )}
      </main>

      <footer className="border-t border-slate-800/80 bg-[#070B14] py-10">
        <div className="mx-auto flex max-w-[1200px] flex-col items-start justify-between gap-4 px-6 text-xs text-slate-400 sm:flex-row sm:items-center">
          <div>
            <span className="font-semibold text-slate-200">A4-1 문서 검색 및 분류 시스템</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span>Python · NumPy · Smooth TF-IDF · L2 Cosine Search · BM25 &amp; Inverted Index</span>
          </div>

          <div className="flex flex-wrap items-center gap-5">
            <button
              type="button"
              onClick={activeView === 'graph' ? () => handleNavigatePortfolio('overview') : handleOpenGraph}
              className="hover:text-sky-300 transition-colors cursor-pointer"
            >
              {activeView === 'graph' ? '포트폴리오 홈' : '노드 그래프 익스플로러'}
            </button>
            <a
              href={PPT_PDF_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors"
            >
              <span>설계 리뷰 PDF (17p)</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
            <a
              href={QNA_DOC_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors"
            >
              <span>학습 Q&amp;A 문서</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-sky-300 transition-colors"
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
