export async function request(url: string, body?: object) {
  const form = body instanceof FormData;
  const response = await fetch(
    "/api/" + url,
    body
      ? {
          method: "POST",
          headers: form ? {} : { "Content-Type": "application/json" },
          body: form ? body : JSON.stringify(body),
        }
      : {},
  );
  if (!response.ok)
    throw Error(
      (await response.json().catch(() => ({}))).detail || response.statusText,
    );
  return response.json();
}
export async function job(
  url: string,
  body: object,
  report: (s: string) => void,
  onStart?: (id: string) => void,
) {
  const { job_id } = await request(url, body);
  onStart?.(job_id);
  for (;;) {
    const result = await new Promise<any>((resolve, reject) => {
      const ws = new WebSocket(
        (location.protocol === "https:" ? "wss://" : "ws://") +
          location.host +
          "/api/ws/" +
          job_id,
      );
      ws.onmessage = (e) => {
        const j = JSON.parse(e.data);
        report(j.message);
        if (j.state === "done") resolve(j.result);
        if (["failed", "cancelled"].includes(j.state)) reject(Error(j.message));
      };
      ws.onclose = () => resolve(null);
    });
    if (result) return result;
    const j = await request("cleanup/status/" + job_id);
    if (j.state === "done") return j.result;
    if (["failed", "cancelled"].includes(j.state)) throw Error(j.message);
    await new Promise((r) => setTimeout(r, 900));
  }
}
