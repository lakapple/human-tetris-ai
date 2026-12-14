export function GET(): Response {
  const debug =
    process.env.DEBUG === "1" || process.env.DEBUG === "true";

  return new Response(JSON.stringify({ debug }), {
    status: 200,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store, must-revalidate",
    },
  });
}
