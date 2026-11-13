import type { AnalysisRecord } from "../types";

const DATABASE_NAME = "maizvision-history";
const DATABASE_VERSION = 1;
const STORE_NAME = "analyses";
// Tope del historial: un bucle de 2 FPS generaria ~7200 registros/hora con
// miniatura si no se poda. Se conservan los mas recientes.
const MAX_RECORDS = 500;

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
  const database = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(STORE_NAME, "readwrite");
    const store = transaction.objectStore(STORE_NAME);
    const index = store.index("createdAt");
    const putRequest = store.put(record);
    putRequest.onsuccess = () => {
      const countRequest = index.count();
      countRequest.onsuccess = () => {
        const total = countRequest.result;
        if (total <= MAX_RECORDS) {
          return;
        }
        let toDelete = total - MAX_RECORDS;
        const cursorRequest = index.openCursor();
        cursorRequest.onsuccess = () => {
          const cursor = cursorRequest.result;
          if (!cursor || toDelete <= 0) {
            return;
          }
          store.delete(cursor.primaryKey);
          toDelete -= 1;
          cursor.continue();
        };
        cursorRequest.onerror = () => reject(cursorRequest.error ?? new Error("Error al podar el historial."));
      };
      countRequest.onerror = () => reject(countRequest.error ?? new Error("Error al contar el historial."));
    };
    putRequest.onerror = () => reject(putRequest.error ?? new Error("No se pudo guardar el registro."));
    transaction.oncomplete = () => {
      database.close();
      resolve();
    };
    transaction.onerror = () => {
      database.close();
      reject(transaction.error ?? new Error("Error en la transacción del historial."));
    };
  });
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
