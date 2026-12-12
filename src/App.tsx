import { useState } from 'react';
import { Download } from 'lucide-react';
import { ArchitectureView } from './components/ArchitectureView';
import { CodebaseExplorer } from './components/CodebaseExplorer';
import { PipelineLab } from './components/PipelineLab';
import { RegressionSuite } from './components/RegressionSuite';
import { downloadScannerCoreZip } from './utils/cppProjectFiles';

type ActiveSection = 'lab' | 'regression' | 'architecture' | 'codebase';

const NAV_ITEMS: Array<{ id: ActiveSection; label: string }> = [
  { id: 'lab', label: 'Pipeline Lab' },
  { id: 'regression', label: 'Regression Suite' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'codebase', label: 'C++ Codebase' },
];

export default function App() {
  const [section, setSection] = useState<ActiveSection>('lab');
  const [isDownloading, setIsDownloading] = useState(false);

  const handleDownloadZip = async () => {
    setIsDownloading(true);
    try {
      await downloadScannerCoreZip();
    } finally {
      setIsDownloading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Three-zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setSection('lab');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Scanner Core
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const active = section === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSection(item.id)}
                  className={`text-sm font-medium py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'text-slate-900 border-slate-900'
                      : 'text-slate-600 border-transparent hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => void handleDownloadZip()}
              disabled={isDownloading}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              {isDownloading ? 'Packaging...' : 'Download C++ Project'}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
              Stage 1 Document Scanner Vision Pipeline
            </h1>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <span>C++17 &amp; OpenCV 4.x</span>
              <span aria-hidden="true">·</span>
              <span>Offline First</span>
              <span aria-hidden="true">·</span>
              <span>CMake &amp; GoogleTest</span>
              <span aria-hidden="true">·</span>
              <span>Interactive Browser Engine</span>
            </div>
          </div>
        </div>

        {section === 'lab' && <PipelineLab />}
        {section === 'regression' && <RegressionSuite />}
        {section === 'architecture' && <ArchitectureView />}
        {section === 'codebase' && <CodebaseExplorer />}
      </main>
    </div>
  );
}
