import JSZip from 'jszip';
import clangTidyRaw from '../../scanner-core/.clang-tidy?raw';

const globFiles = import.meta.glob<string>(
  '/scanner-core/**/*.{hpp,cpp,txt,md}',
  {
    query: '?raw',
    import: 'default',
    eager: true,
  }
);

export interface ProjectFileEntry {
  path: string; // relative to scanner-core/
  folder: 'root' | 'include' | 'src' | 'tests' | 'assets';
  content: string;
}

export function getScannerCoreFiles(): ProjectFileEntry[] {
  const entries: ProjectFileEntry[] = [];

  for (const [absPath, content] of Object.entries(globFiles)) {
    const rel = absPath.replace(/^\/scanner-core\//, '');
    let folder: ProjectFileEntry['folder'] = 'root';
    if (rel.startsWith('include/')) folder = 'include';
    else if (rel.startsWith('src/')) folder = 'src';
    else if (rel.startsWith('tests/')) folder = 'tests';
    else if (rel.startsWith('assets/')) folder = 'assets';

    entries.push({ path: rel, folder, content });
  }

  entries.push({
    path: '.clang-tidy',
    folder: 'root',
    content: clangTidyRaw,
  });

  const folderOrder: Record<ProjectFileEntry['folder'], number> = {
    root: 0,
    include: 1,
    src: 2,
    tests: 3,
    assets: 4,
  };

  return entries.sort((a, b) => {
    const fo = folderOrder[a.folder] - folderOrder[b.folder];
    if (fo !== 0) return fo;
    return a.path.localeCompare(b.path);
  });
}

export async function downloadScannerCoreZip(): Promise<void> {
  const zip = new JSZip();
  const root = zip.folder('scanner-core');
  if (!root) return;

  for (const file of getScannerCoreFiles()) {
    root.file(file.path, file.content);
  }

  // Ensure empty asset category directories exist in archive
  root.file('assets/receipts/.gitkeep', '');
  root.file('assets/shadows/.gitkeep', '');
  root.file('assets/wrinkled_pages/.gitkeep', '');
  root.file('assets/synthetic/.gitkeep', '');

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'scanner-core-cpp17.zip';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
