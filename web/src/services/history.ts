import type { AnalysisRecord } from "../types";

const DATABASE_NAME = "maizvision-history";
const DATABASE_VERSION = 1;
const STORE_NAME = "analyses";

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
    request.onupgradeneeded = () => {
      const database = request.result;
      if (!database.objectStoreNames.contains(STORE_NAME)) {
        const store = database.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex("createdAt", "createdAt");
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("No se pudo abrir el historial."));
  });
}

function runTransaction<T>(
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  return openDatabase().then(
    (database) =>
      new Promise<T>((resolve, reject) => {
        const transaction = database.transaction(STORE_NAME, mode);
        const request = action(transaction.objectStore(STORE_NAME));
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error ?? new Error("Error en el historial."));
        transaction.oncomplete = () => database.close();
      }),
  );
}

export async function listHistory(): Promise<AnalysisRecord[]> {
  const records = await runTransaction<AnalysisRecord[]>("readonly", (store) =>
    store.getAll(),
  );
  return records
    .slice()
    .sort((left, right) => right.createdAt.localeCompare(left.createdAt));
}

export async function saveRecord(record: AnalysisRecord): Promise<void> {
  await runTransaction("readwrite", (store) => store.put(record));
}

export async function deleteRecord(id: string): Promise<void> {
  await runTransaction("readwrite", (store) => store.delete(id));
}

export async function clearHistory(): Promise<void> {
  await runTransaction("readwrite", (store) => store.clear());
}

export function isHistorySupported(): boolean {
  return typeof indexedDB !== "undefined";
}
