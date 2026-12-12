import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2, Search } from 'lucide-react';
import {
  downloadScannerCoreZip,
  getScannerCoreFiles,
} from '../utils/cppProjectFiles';

export const CodebaseExplorer: React.FC = () => {
  const files = useMemo(() => getScannerCoreFiles(), []);
  const [selectedPath, setSelectedPath] = useState<string>(
    files[0]?.path ?? 'CMakeLists.txt'
  );
  const [search, setSearch] = useState('');
  const [copied, setCopied] = useState(false);

  const filteredFiles = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) => f.path.toLowerCase().includes(q));
  }, [files, search]);

  const activeFile = useMemo(
    () => files.find((f) => f.path === selectedPath) ?? files[0],
    [files, selectedPath]
  );

  const handleCopy = () => {
    if (!activeFile) return;
    navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const lines = useMemo(
    () => (activeFile ? activeFile.content.split('\n') : []),
    [activeFile]
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[290px_1fr] gap-6 items-start">
      {/* File Tree Sidebar */}
      <aside className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">scanner-core/</h2>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            {files.length} files
          </span>
        </div>

        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter files..."
            aria-label="Filter C++ project files"
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900"
          />
        </div>

        <nav className="max-h-[540px] overflow-y-auto space-y-0.5 pr-1">
          {filteredFiles.map((file) => {
            const isSelected = activeFile?.path === file.path;
            return (
              <button
                key={file.path}
                type="button"
                onClick={() => setSelectedPath(file.path)}
                className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left text-xs font-mono transition-colors ${
                  isSelected
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-75" />
                <span className="truncate">{file.path}</span>
              </button>
            );
          })}
          {filteredFiles.length === 0 && (
            <div className="py-6 text-center text-xs text-slate-500">
              No matching files
            </div>
          )}
        </nav>

        <button
          type="button"
          onClick={() => void downloadScannerCoreZip()}
          className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          Download Full ZIP
        </button>
      </aside>

      {/* Source Viewer */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden min-w-0">
        <div className="flex items-center justify-between gap-4 px-5 py-3.5 border-b border-slate-200 bg-slate-50">
          <div className="flex items-center gap-2 text-xs text-slate-600 min-w-0">
            <span className="font-mono font-semibold text-slate-900 truncate">
              scanner-core/{activeFile?.path}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums whitespace-nowrap">
              {lines.length} lines
            </span>
          </div>

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            {copied ? (
              <Check className="w-3.5 h-3.5 text-emerald-700" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copied ? 'Copied' : 'Copy File'}
          </button>
        </div>

        <div className="bg-slate-950 text-slate-100 overflow-x-auto max-h-[640px] overflow-y-auto p-4 font-mono text-xs leading-relaxed">
          <table className="w-full border-collapse">
            <tbody>
              {lines.map((line, i) => (
                <tr key={i} className="hover:bg-slate-900/70">
                  <td className="select-none pr-4 text-right text-slate-500 tabular-nums w-10 align-top">
                    {i + 1}
                  </td>
                  <td className="whitespace-pre text-slate-100">{line || ' '}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
