import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Upload, X, Loader2 } from 'lucide-react';
import { SupportedType } from '../types';
import { apiFetch, describeError } from '../lib/api';

interface UploadQueueItem {
  id: string;
  file: File;
  title: string;
  status: 'queued' | 'processing' | 'indexed' | 'error';
  text?: string;
  invalid?: boolean;
  error?: string;
}

interface UploadDropzoneProps {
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

const extensions = (type: SupportedType) =>
  type.extension.split(',').map(ext => ext.trim().replace(/^\./, '').toLowerCase());

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({ onUploadComplete, onClose }) => {
  const [queue, setQueue] = useState<UploadQueueItem[]>([]);
  const [formats, setFormats] = useState<{ types: SupportedType[]; maxUploadBytes: number }>();
  const [formatsError, setFormatsError] = useState('');
  const [isDragOver, setIsDragOver] = useState(false);
  const [showTextInput, setShowTextInput] = useState(false);
  const [textContent, setTextContent] = useState('');
  const [textTitle, setTextTitle] = useState('');
  const active = useRef(new Set<string>());
  const busy = queue.some(item => item.status === 'queued' || item.status === 'processing');

  const loadFormats = useCallback(async () => {
    setFormatsError('');
    try {
      setFormats(await apiFetch('/documents/supported-types'));
    } catch (error) {
      setFormatsError(describeError(error, 'Could not load supported formats'));
    }
  }, []);

  useEffect(() => { void loadFormats(); }, [loadFormats]);

  const supportedTypes = formats?.types ?? [];
  const maxBytes = formats?.maxUploadBytes ?? MAX_FILE_SIZE;
  const supportedExtensions = supportedTypes.flatMap(extensions).map(ext => '.' + ext).join(',');
  const getFileTypeLabel = (file: File) => {
    const name = file.name.toLowerCase();
    return supportedTypes.find(type =>
      extensions(type).some(ext => name === ext || name.endsWith('.' + ext))
    )?.label;
  };

  const addFiles = (files: FileList) => {
    if (!formats) return;
    const items = Array.from(files, (file): UploadQueueItem => {
      const error = !file.size ? 'File is empty' :
        file.size > maxBytes ? 'File exceeds ' + formatSize(maxBytes) + ' limit' :
        !getFileTypeLabel(file) ? 'File type is not supported' : undefined;
      return {
        id: crypto.randomUUID(), file, title: file.name.replace(/\.[^/.]+$/, '').trim() || file.name,
        status: error ? 'error' : 'queued', invalid: Boolean(error), error,
      };
    });
    setQueue(prev => [...prev, ...items]);
  };

  const handleDrop = (event: React.DragEvent) => {
    event.preventDefault();
    setIsDragOver(false);
    addFiles(event.dataTransfer.files);
  };

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files) addFiles(event.target.files);
    event.target.value = '';
  };

  const uploadFile = useCallback(async (item: UploadQueueItem) => {
    active.current.add(item.id);
    const update = (update: Partial<UploadQueueItem>) => {
      setQueue(prev => prev.map(row => row.id === item.id ? { ...row, ...update } : row));
    };
    update({ status: 'processing' });
    try {
      if (item.text !== undefined) {
        await apiFetch('/documents/upload', {
          method: 'POST',
          body: { title: item.title, filename: item.file.name, textContent: item.text },
        });
      } else {
        const body = new FormData();
        body.append('file', item.file);
        body.append('title', item.title);
        await apiFetch('/documents/upload-file', { method: 'POST', body });
      }
      update({ status: 'indexed' });
      onUploadComplete();
    } catch (error) {
      update({ status: 'error', error: describeError(error, 'Upload failed') });
    } finally {
      active.current.delete(item.id);
    }
  }, [onUploadComplete]);

  useEffect(() => {
    const available = MAX_CONCURRENT_UPLOADS - active.current.size;
    queue.filter(item => item.status === 'queued' && !active.current.has(item.id))
      .slice(0, available).forEach(item => { void uploadFile(item); });
  }, [queue, uploadFile]);

  const uploadTextContent = () => {
    const title = textTitle.trim();
    const text = textContent.trim();
    if (!title || !text) return;
    const item: UploadQueueItem = {
      id: crypto.randomUUID(), title, text, status: 'queued',
      file: new File([text], title + '.txt', { type: 'text/plain' }),
    };
    setQueue(prev => [...prev, item]);
    setTextTitle('');
    setTextContent('');
    setShowTextInput(false);
  };

  const retryUpload = (id: string) => {
    setQueue(prev => prev.map(item => item.id === id && !item.invalid
      ? { ...item, status: 'queued', error: undefined } : item));
  };

  const removeFromQueue = (id: string) => {
    setQueue(prev => prev.filter(item => item.id !== id));
  };

  return (
    <div role="dialog" aria-modal="true" aria-label="Ingest Documents" className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className={`bg-slate-900 border border-slate-800 rounded-lg w-full max-w-2xl shadow-2xl flex flex-col transition-all ${isDragOver ? 'border-indigo-500/50 bg-slate-900/80' : ''}`}>
        <div className="flex items-center justify-between p-4 border-b border-slate-800">
          <h3 className="text-sm font-semibold text-white">Ingest Documents</h3>
          <button
            onClick={onClose}
            disabled={busy}
            aria-label="Close upload dialog"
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
            onDragOver={event => { event.preventDefault(); setIsDragOver(true); }}
            onDragLeave={() => setIsDragOver(false)}
          >
            <input
              type="file"
              id="file-upload"
              multiple
              disabled={!formats}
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
                Up to {MAX_CONCURRENT_UPLOADS} files at a time · Max {formatSize(maxBytes)} each
              </p>
              <p className="text-slate-500 text-[11px] mt-1">
                {formats ? 'Supported: ' + supportedTypes.map(t => t.label).join(', ') : 'Loading supported file types…'}
              </p>
            </label>
          </div>

          {formatsError && (
            <p role="alert" className="text-red-400">
              {formatsError} <button type="button" className="underline" onClick={loadFormats}>Retry</button>
            </p>
          )}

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
                {queue.some(i => i.status === 'processing') && (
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
                        {React.createElement(getFileIcon(item.file))}
                        <div className="min-w-0">
                          <p className="font-medium text-white truncate">{item.title || item.file.name}</p>
                          <p className="text-[11px] text-slate-500 flex items-center gap-1.5">
                            <span>{getFileTypeLabel(item.file) ?? 'Document'}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono">{formatSize(item.file.size)}</span>
                          </p>
                        </div>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        {item.status === 'queued' && (
                          <span className="text-[11px] text-slate-400">Queued</span>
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
                        {item.status === 'error' && !item.invalid && (
                          <button
                            onClick={() => retryUpload(item.id)}
                            className="px-2 py-1 text-[11px] text-indigo-400 hover:text-indigo-300 border border-indigo-800/50 rounded"
                          >
                            Retry
                          </button>
                        )}
                        <button
                          onClick={() => removeFromQueue(item.id)}
                          disabled={item.status === 'processing'}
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
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="pt-2 flex justify-end gap-2 border-t border-slate-800">
            <button
              type="button"
              onClick={onClose}
            disabled={busy}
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
