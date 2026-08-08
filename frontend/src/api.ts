export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    throw new Error(await readError(resp));
  }
  return resp.json() as Promise<T>;
}

export async function apiUpload<T>(path: string, file: File, filename: string): Promise<T> {
  const form = new FormData();
  form.append("file", file, filename);
  const resp = await fetch(path, { method: "POST", body: form });
  if (!resp.ok) {
    throw new Error(await readError(resp));
  }
  return resp.json() as Promise<T>;
}

async function readError(resp: Response): Promise<string> {
  let detail = resp.statusText;
  try {
    const body = await resp.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body);
  } catch {
    /* 非 JSON 错误体，用默认状态文本 */
  }
  return detail;
}
