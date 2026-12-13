import React, { useCallback, useState } from 'react';
import { Upload, X, Loader2 } from 'lucide-react';
import { SupportedType } from '../types';
import { apiFetch, describeError } from '../lib/api';

interface UploadQueueItem {
  id: string;
  file: File;
  title: string;
  status: 'queued' | 'uploading' | 'processing' | 'indexed' | 'error';
  progress: number;
  error?: string;
  documentId?: string;
}

interface UploadDropzoneProps {
  supportedTypes: SupportedType[];
  onUploadComplete: () => void;
  onClose: () => void;
}

const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25MB
const MAX_CONCURRENT_UPLOADS = 2;

const FILE_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  pdf: () => <svg className="w-7 h-7 text-red-400" fill="currentColor" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/></svg>,
  docx: () => <svg className="w-7 h-7 text-blue-400" fill="currentColor" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/></svg>,
  default: () => <svg className="w-7 h-7 text-slate-400" fill="currentColor" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/></svg>,
};

function getFileIcon(file: File) {
  const ext = file.name.split('.').pop()?.toLowerCase();
  if (ext && FILE_ICONS[ext]) return FILE_ICONS[ext];
  return FILE_ICONS.default;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function getExtensionFromMime(mime: string): string {
  const mimeMap: Record<string, string> = {
    'application/pdf': '.pdf',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': '.pptx',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': '.xlsx',
    'text/csv': '.csv',
    'text/html': '.html',
    'application/json': '.json',
    'application/epub+zip': '.epub',
    'text/plain': '.txt',
    'text/markdown': '.md',
  };
  return mimeMap[mime] || '';
}

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({
  supportedTypes,
  onUploadComplete,
  onClose,
}) => {
  const [queue, setQueue] = useState<UploadQueueItem[]>([]);
  const [isDragOver, setIsDragOver] = useState(false);
  const [supportedExtensions, setSupportedExtensions] = useState<string>('');
  const [showTextInput, setShowTextInput] = useState(false);
  const [textContent, setTextContent] = useState('');
  const [textTitle, setTextTitle] = useState('');

  // Build accept attribute from supported types
  React.useEffect(() => {
    const extensions = supportedTypes
      .flatMap(t => t.extension.split(',').map(e => e.trim()))
      .filter(e => e && !e.includes(' '))
      .join(',');
    setSupportedExtensions(extensions);
  }, [supportedTypes]);

  const validateFile = (file: File): string | null => {
    if (file.size > MAX_FILE_SIZE) {
      return `File exceeds ${formatSize(MAX_FILE_SIZE)} limit`;
    }
    
    const ext = file.name.split('.').pop()?.toLowerCase();
    const allowedExtensions = supportedTypes.flatMap(t => 
      t.extension.split(',').map(e => e.trim().toLowerCase())
    ).filter(Boolean);
    
    if (ext && !allowedExtensions.includes(ext) && !allowedExtensions.some(a => a.includes('.'))) {
      return `File type .${ext} is not supported`;
    }
    
    return null;
  };

  const addFiles = useCallback((files: FileList | File[]) => {
    const newItems: UploadQueueItem[] = [];
    
    Array.from(files).forEach(file => {
      const error = validateFile(file);
      if (error) {
        newItems.push({
          id: crypto.randomUUID(),
          file,
          title: file.name.replace(/\.[^/.]+$/, ''),
          status: 'error',
          progress: 0,
          error,
        });
        return;
      }

      newItems.push({
        id: crypto.randomUUID(),
        file,
        title: file.name.replace(/\.[^/.]+$/, ''),
        status: 'queued',
        progress: 0,
      });
    });

    setQueue(prev => [...prev, ...newItems]);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files.length > 0) {
      addFiles(e.dataTransfer.files);
    }
  }, [addFiles]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  }, []);

  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      addFiles(e.target.files);
      e.target.value = '';
    }
  }, [addFiles]);

  const uploadFile = async (item: UploadQueueItem) => {
    setQueue(prev => prev.map(i => i.id === item.id ? { ...i, status: 'uploading' } : i));

    try {
      const fileBase64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const result = reader.result as string;
          const base64 = result.split(',')[1] || result;
          resolve(base64);
        };
        reader.onerror = reject;
        reader.readAsDataURL(item.file);
      });

      setQueue(prev => prev.map(i => i.id === item.id ? { ...i, status: 'processing', progress: 50 } : i));

      const res = await apiFetch<{ document: { id: string } }>('/documents/upload', {
        method: 'POST',
        body: {
          title: item.title.trim(),
          filename: item.file.name,
          fileBase64,
          fileSize: item.file.size,
        },
      });

      setQueue(prev => prev.map(i => i.id === item.id ? { 
        ...i, 
        status: 'indexed', 
        progress: 100,
        documentId: res.document?.id 
      } : i));

      onUploadComplete();
    } catch (err) {
      setQueue(prev => prev.map(i => i.id === item.id ? { 
        ...i, 
        status: 'error', 
        error: describeError(err, 'Upload failed') 
      } : i));
    }
  }, []);

  const uploadTextContent = async () => {
    if (!textContent.trim() || !textTitle.trim()) return;

    const id = crypto.randomUUID();
    setQueue(prev => [...prev, {
      id,
      file: new File([textContent], `${textTitle}.txt`, { type: 'text/plain' }),
      title: textTitle,
      status: 'uploading',
      progress: 0,
    }]);

    try {
      const res = await apiFetch<{ document: { id: string } }>('/documents/upload', {
        method: 'POST',
        body: {
          title: textTitle.trim(),
          filename: `${textTitle.trim()}.txt`,
          textContent: textContent.trim(),
          fileSize: textContent.length,
        },
      });

      setQueue(prev => prev.map(i => i.id === id ? { 
        ...i, 
        status: 'indexed', 
        progress: 100,
        documentId: res.document?.id 
      } : i));

      setTextContent('');
      setTextTitle('');
      setShowTextInput(false);
      onUploadComplete();
    } catch (err) {
      setQueue(prev => prev.map(i => i.id === id ? { 
        ...i, 
        status: 'error', 
        error: describeError(err, 'Upload failed') 
      } : i));
    }
  };

  const retryUpload = (id: string) => {
    const item = queue.find(i => i.id === id);
    if (item && item.status === 'error') {
      setQueue(prev => prev.map(i => i.id === id ? { ...i, status: 'queued', progress: 0, error: undefined } : i));
    }
  };

  const removeFromQueue = (id: string) => {
    setQueue(prev => prev.filter(i => i.id !== id));
  };

  // Process queue with concurrency limit
  React.useEffect(() => {
    const processing = queue.filter(i => i.status === 'uploading' || i.status === 'processing').length;
    const queued = queue.find(i => i.status === 'queued');
    
    if (queued && processing < MAX_CONCURRENT_UPLOADS) {
      uploadFile(queued);
    }
  }, [queue, uploadFile]);

  const getFileTypeLabel = (file: File) => {
    const ext = file.name.split('.').pop()?.toLowerCase();
    const type = supportedTypes.find(t => 
      t.extension.split(',').map(e => e.trim().toLowerCase()).includes(ext || '')
    );
    return type?.label || 'Document';
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className={`bg-slate-900 border border-slate-800 rounded-lg w-full max-w-2xl shadow-2xl flex flex-col transition-all ${isDragOver ? 'border-indigo-500/50 bg-slate-900/80' : ''}`}>
        <div className="flex items-center justify-between p-4 border-b border-slate-800">
          <h3 className="text-sm font-semibold text-white">Ingest Documents</h3>
          <button
            onClick={onClose}
            className="p-1 text-slate-400 hover:text-white rounded transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 text-xs">
          {/* Dropzone */}
          <div
            className={`border-2 border-dashed rounded-lg p-6 text-center transition-all cursor-pointer ${
              isDragOver 
                ? 'border-indigo-500 bg-indigo-950/30' 
                : 'border-slate-800 hover:border-slate-700 bg-slate-950/60'
            }`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
          >
            <input
              type="file"
              id="file-upload"
              multiple
              accept={supportedExtensions}
              onChange={handleFileSelect}
              className="hidden"
            />
            <label htmlFor="file-upload" className="cursor-pointer block">
              <Upload className="w-10 h-10 text-indigo-400 mx-auto mb-3" />
              <p className="text-indigo-400 font-semibold mb-1">
                Click to choose files or drag and drop
              </p>
              <p className="text-slate-500 text-[11px]">
                Up to {MAX_CONCURRENT_UPLOADS} files at a time · Max {formatSize(MAX_FILE_SIZE)} each
              </p>
              <p className="text-slate-500 text-[11px] mt-1">
                Supported: {supportedTypes.map(t => t.label).join(', ')}
              </p>
            </label>
          </div>

          {/* Or paste text */}
          <button
            type="button"
            onClick={() => setShowTextInput(!showTextInput)}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 text-slate-400 hover:text-white bg-slate-800/50 rounded transition-colors"
          >
            <span>Or paste text / markdown instead</span>
          </button>

          {showTextInput && (
            <div className="space-y-3 border-t border-slate-800 pt-4">
              <div>
                <label className="block text-slate-300 font-medium mb-1">
                  Document Title <span className="text-red-400">*</span>
                </label>
                <input
                  type="text"
                  placeholder="e.g. Meeting Notes"
                  value={textTitle}
                  onChange={(e) => setTextTitle(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-indigo-500"
                />
              </div>
              <div>
                <label className="block text-slate-300 font-medium mb-1">
                  Text / Markdown Content
                </label>
                <textarea
                  rows={5}
                  placeholder="Paste your text or markdown here..."
                  value={textContent}
                  onChange={(e) => setTextContent(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500 font-mono text-[11px]"
                />
              </div>
              <button
                type="button"
                onClick={uploadTextContent}
                disabled={!textContent.trim() || !textTitle.trim()}
                className="w-full px-4 py-2 rounded font-semibold text-white bg-indigo-600 hover:bg-indigo-500 transition-colors disabled:opacity-50"
              >
                Ingest Text
              </button>
            </div>
          )}

          {/* Upload Queue */}
          {queue.length > 0 && (
            <div className="border-t border-slate-800 pt-4 space-y-3 max-h-64 overflow-y-auto">
              <div className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                <span>Upload Queue ({queue.length})</span>
                {queue.some(i => i.status === 'uploading' || i.status === 'processing') && (
                  <Loader2 className="w-3.5 h-3.5 text-indigo-400 animate-spin" />
                )}
              </div>
              <div className="space-y-2">
                {queue.map(item => (
                  <div
                    key={item.id}
                    className={`p-3 bg-slate-950 border rounded-md text-xs space-y-1.5 transition-colors ${
                      item.status === 'error' ? 'border-red-800/50 bg-red-950/20' :
                      item.status === 'indexed' ? 'border-emerald-800/50 bg-emerald-950/20' :
                      'border-slate-800/80'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        {getFileIcon(item.file)}
                        <div className="min-w-0">
                          <p className="font-medium text-white truncate">{item.title || item.file.name}</p>
                          <p className="text-[11px] text-slate-500 flex items-center gap-1.5">
                            <span>{getFileTypeLabel(item.file)}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono">{formatSize(item.file.size)}</span>
                          </p>
                        </div>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        {item.status === 'queued' && (
                          <span className="text-[11px] text-slate-400">Queued</span>
                        )}
                        {item.status === 'uploading' && (
                          <div className="flex items-center gap-2 w-32">
                            <div className="h-1.5 bg-slate-800 rounded-full flex-1 overflow-hidden">
                              <div 
                                className="h-full bg-indigo-500 rounded-full transition-all"
                                style={{ width: `${item.progress}%` }}
                              />
                            </div>
                            <span className="text-[11px] text-slate-400 font-mono">{item.progress}%</span>
                          </div>
                        )}
                        {item.status === 'processing' && (
                          <div className="flex items-center gap-2">
                            <Loader2 className="w-3.5 h-3.5 text-indigo-400 animate-spin" />
                            <span className="text-[11px] text-indigo-400">Processing</span>
                          </div>
                        )}
                        {item.status === 'indexed' && (
                          <span className="text-[11px] text-emerald-400 font-medium">Indexed</span>
                        )}
                        {item.status === 'error' && (
                          <span className="text-[11px] text-red-400 font-medium">Failed</span>
                        )}
                        {item.status === 'error' && (
                          <button
                            onClick={() => retryUpload(item.id)}
                            className="px-2 py-1 text-[11px] text-indigo-400 hover:text-indigo-300 border border-indigo-800/50 rounded"
                          >
                            Retry
                          </button>
                        )}
                        <button
                          onClick={() => removeFromQueue(item.id)}
                          className="p-1 text-slate-500 hover:text-red-400 transition-colors"
                          title="Remove from queue"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    {item.error && (
                      <p className="text-red-400 text-[11px] pl-10">{item.error}</p>
                    )}
                    {item.status === 'uploading' && (
                      <div className="h-1 bg-slate-800 rounded-full overflow-hidden ml-10">
                        <div 
                          className="h-full bg-indigo-500 rounded-full transition-all"
                          style={{ width: `${item.progress}%` }}
                        />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="pt-2 flex justify-end gap-2 border-t border-slate-800">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-1.5 rounded text-slate-300 bg-slate-800 hover:bg-slate-700 transition-colors"
            >
              Close
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default UploadDropzone;