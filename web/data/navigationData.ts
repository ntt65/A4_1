export type PageId =
  | 'overview'
  | 'architecture'
  | 'math'
  | 'simulator'
  | 'node-graph'
  | 'code-review'
  | 'benchmarks'
  | 'engineering';

export type CodeReviewTarget = 'm1' | 'm2' | 'm3' | 'm4' | 'bonus';
export type NodeGraphTarget = 'search' | 'classify';
export type BenchmarkTarget = 'classifier' | 'misclassified' | 'inverted' | 'tf-bm25';
export type EngineeringTarget = 'csr' | 'scaling' | 'geometry' | 'roadmap';

export type PageSubTarget =
  | CodeReviewTarget
  | NodeGraphTarget
  | BenchmarkTarget
  | EngineeringTarget;

export interface DeepLinkIntent {
  page: PageId;
  subTarget?: PageSubTarget;
  nonce: number;
}

export type NavigatePageFn = (page: PageId, subTarget?: PageSubTarget) => void;

export interface PageMeta {
  id: PageId;
  order: string;
  label: string;
  phaseLabel: string;
  hash: string;
  summary: string;
  highlights: string;
  maxWidthClass: string;
}

export const PAGE_REGISTRY: PageMeta[] = [
  {
    id: 'overview',
    order: '01',
    label: '개요',
    phaseLabel: '진입 · 허브',
    hash: '#overview',
    summary: '프로젝트 핵심 요약, 실행 환경 명세, 4대 실측 지표와 7단계 학습 로드맵 허브',
    highlights: '92.48% 분류 · 2.33e-15 오차 · 7단계 안내',
    maxWidthClass: 'max-w-[1280px]',
  },
  {
    id: 'architecture',
    order: '02',
    label: '아키텍처',
    phaseLabel: '개념 이해',
    hash: '#architecture',
    summary: '전처리·TF-IDF·검색·분류·역색인 5단계 모듈 구조와 핵심 기술 Q1–Q5 인포그래픽',
    highlights: '5단계 모듈 흐름 · Q1–Q5 검증 근거',
    maxWidthClass: 'max-w-[1280px]',
  },
  {
    id: 'math',
    order: '03',
    label: '수학 원리',
    phaseLabel: '수학 직관',
    hash: '#math',
    summary: '벡터·내적·L2 정규화·고차원 사잇각 원리와 TF-IDF에서 코사인 내적까지의 1:1 코드 매핑',
    highlights: 'L2 코사인 공간 · 5단계 원리 · D̂ @ q̂ 매핑',
    maxWidthClass: 'max-w-[1280px]',
  },
  {
    id: 'simulator',
    order: '04',
    label: '시뮬레이터',
    phaseLabel: '체험 1',
    hash: '#simulator',
    summary: '문서와 질의를 직접 수정하며 2-Phase TF-IDF·L2 정규화·코사인 유사도를 실시간 검증',
    highlights: '영문/한국어 실시간 계산 · 행렬 표 인스펙터',
    maxWidthClass: 'max-w-[1360px]',
  },
  {
    id: 'node-graph',
    order: '05',
    label: '노드 그래프',
    phaseLabel: '체험 2',
    hash: '#node-graph',
    summary: '토큰 가중치 전파와 코사인 검색, 4클래스 선형 분류 점수 흐름을 인터랙티브 그래프로 탐색',
    highlights: '검색·분류 2모드 · 벡터 고정 비교',
    maxWidthClass: 'max-w-[1360px]',
  },
  {
    id: 'code-review',
    order: '06',
    label: '코드 리뷰',
    phaseLabel: '구현 분석',
    hash: '#code-review',
    summary: '노트북(M1~M4·Bonus) NumPy 실제 구현을 전체 너비 주석 코드와 메서드·설계 포인트로 리뷰',
    highlights: 'M1~Bonus 전체 코드 · 2×2 손계산 추적',
    maxWidthClass: 'max-w-[1360px]',
  },
  {
    id: 'benchmarks',
    order: '07',
    label: '실측 지표',
    phaseLabel: '정량 검증',
    hash: '#benchmarks',
    summary: '758건 테스트 혼동 행렬, 실제 오분류 5건 마진 분해, 역색인 가속과 TF/BM25 비교 곡선',
    highlights: '오분류 5건 분해 · 역색인 73×~193× 가속',
    maxWidthClass: 'max-w-[1280px]',
  },
  {
    id: 'engineering',
    order: '08',
    label: '심화 설계',
    phaseLabel: '확장 로드맵',
    hash: '#engineering',
    summary: 'CSR 3배열 압축, BM25 포화 수학, 고차원 직교성·O(N) Top-K 및 Dense Bi-encoder 로드맵',
    highlights: 'CSR 메모리 분석 · 17p 설계 리뷰 PDF',
    maxWidthClass: 'max-w-[1280px]',
  },
];

export const PAGE_MAP: Record<PageId, PageMeta> = PAGE_REGISTRY.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<PageId, PageMeta>
);

const VALID_CODE_TARGETS = new Set<string>(['m1', 'm2', 'm3', 'm4', 'bonus']);
const VALID_GRAPH_TARGETS = new Set<string>(['search', 'classify']);
const VALID_BENCHMARK_TARGETS = new Set<string>(['classifier', 'misclassified', 'inverted', 'tf-bm25']);
const VALID_ENGINEERING_TARGETS = new Set<string>(['csr', 'scaling', 'geometry', 'roadmap']);

function isValidSubTarget(page: PageId, raw: string | null): raw is PageSubTarget {
  if (!raw) return false;
  if (page === 'code-review') return VALID_CODE_TARGETS.has(raw);
  if (page === 'node-graph') return VALID_GRAPH_TARGETS.has(raw);
  if (page === 'benchmarks') return VALID_BENCHMARK_TARGETS.has(raw);
  if (page === 'engineering') return VALID_ENGINEERING_TARGETS.has(raw);
  return false;
}

export function parseLocationHash(rawHash: string): { page: PageId; subTarget?: PageSubTarget } {
  const cleaned = rawHash.replace(/^#/, '');
  if (!cleaned) return { page: 'overview' };

  const [rawPagePart, queryPart] = cleaned.split('?');
  const normalized = rawPagePart.trim().toLowerCase();

  let page: PageId = 'overview';
  if (normalized === 'insights' || normalized === 'architecture') {
    page = 'architecture';
  } else if (
    normalized === 'overview' ||
    normalized === 'math' ||
    normalized === 'simulator' ||
    normalized === 'node-graph' ||
    normalized === 'code-review' ||
    normalized === 'benchmarks' ||
    normalized === 'engineering'
  ) {
    page = normalized;
  }

  if (queryPart) {
    const params = new URLSearchParams(queryPart);
    const candidate =
      params.get('module') ??
      params.get('mode') ??
      params.get('focus') ??
      params.get('tab') ??
      params.get('target');
    if (isValidSubTarget(page, candidate)) {
      return { page, subTarget: candidate };
    }
  }

  return { page };
}

export function buildLocationHash(page: PageId, subTarget?: PageSubTarget): string {
  const base = `#${page}`;
  if (!subTarget) return base;
  if (page === 'code-review') return `${base}?module=${subTarget}`;
  if (page === 'node-graph') return `${base}?mode=${subTarget}`;
  if (page === 'benchmarks') return `${base}?focus=${subTarget}`;
  if (page === 'engineering') return `${base}?tab=${subTarget}`;
  return base;
}
