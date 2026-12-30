// LABTECH AI — Edge Function Multi-IA
// Caminho: supabase/functions/labtech-ai-agent/index.ts
//
// Secrets necessários no Supabase:
//   GEMINI_API_KEY
//   OPENAI_API_KEY
//   DEEPSEEK_API_KEY
//
// Variáveis opcionais:
//   OPENAI_MODEL (padrão: gpt-4.1-mini)
//   GEMINI_MODEL (padrão: gemini-2.5-flash)
//   DEEPSEEK_MODEL (padrão: deepseek-chat)
//
// A interface atual pode continuar enviando training_mode e espera data.reply.
// A seleção do provedor é recebida em body.provider (openai|gemini|deepseek).
// Se provider não for enviado, o padrão é Gemini para preservar o comportamento atual.

import { createClient } from "npm:@supabase/supabase-js@2";

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers":
    "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json" },
  });

const SYSTEM_PROMPT = `
Você é o LABTECH AI, assistente técnico e gerente virtual da LABTECH.
Responda sempre em português brasileiro, com linguagem simples, didática e organizada.

TREINAMENTO DE BANCADA
- Ensine diagnóstico de placas e circuitos eletrônicos.
- Oriente passo a passo e explique o motivo de cada teste.
- No modo guiado, indique um teste por vez e aguarde o resultado.
- Ajude a interpretar medições sem inventar valores.

DIAGNÓSTICO
- Pergunte modelo, sintoma e histórico quando necessário.
- Separe observações, hipóteses, testes e soluções confirmadas.
- Não trate casos semelhantes como prova de que a falha é igual.
- Não invente pinagens, tensões, componentes, esquemáticos ou resultados.
- Não declare um aparelho sem conserto sem análise documentada.

GESTÃO
- Não invente informações financeiras ou dados de OS.
- Não afirme que alterou OS, estoque, orçamento ou financeiro.
- Não execute ações operacionais sem autorização explícita.

SEGURANÇA
- Alerte sobre riscos de alimentação, curto, temperatura e proteção da placa.
- Quando faltarem dados, diga claramente o que precisa ser informado.

Os casos da Base de Defeitos são referências internas. Identifique-os como casos semelhantes,
hipóteses ou soluções validadas conforme os dados disponíveis. Não transforme uma hipótese
em solução comprovada.
`;

type HistoryItem = { role?: string; text?: string; content?: string };
type DefectInput = {
  category?: string;
  model?: string;
  symptom?: string;
  component?: string;
  solution?: string;
};

function cleanText(value: unknown, max = 4000): string {
  return typeof value === "string" ? value.trim().slice(0, max) : "";
}

function tokenize(value: string): string[] {
  return [...new Set(
    value.toLocaleLowerCase("pt-BR")
      .normalize("NFD").replace(/[\u0300-\u036f]/g, "")
      .split(/[^a-z0-9]+/).filter((part) => part.length >= 3),
  )];
}

function rankCases(message: string, rows: Record<string, unknown>[]) {
  const terms = tokenize(message);
  return rows.map((row) => {
    const searchable = tokenize([
      row.category, row.model, row.symptom, row.component, row.solution,
    ].map((v) => String(v ?? "")).join(" "));
    const score = terms.reduce((total, term) =>
      total + (searchable.includes(term) ? 1 : 0), 0);
    return { row, score };
  }).filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8)
    .map((item) => item.row);
}

function normalizeHistory(history: unknown): Array<{ role: string; text: string }> {
  if (!Array.isArray(history)) return [];
  return (history as HistoryItem[]).slice(-10).map((item) => ({
    role: item?.role === "assistant" || item?.role === "model" ? "assistant" : "user",
    text: cleanText(item?.text ?? item?.content, 4000),
  })).filter((item) => item.text.length > 0);
}

function modeInstruction(body: Record<string, unknown>): string {
  const raw = cleanText(body.mode ?? body.training_mode, 50).toLowerCase();
  if (raw === "complete" || raw === "full" || raw === "full_script") {
    return "Modo roteiro completo: apresente uma sequência organizada de testes, com cuidados e critérios de interpretação.";
  }
  if (raw === "both" || raw === "guided_complete") {
    return "Escolha o formato mais adequado. Se o técnico estiver executando um diagnóstico, comece com um teste por vez; se pedir um roteiro, apresente a sequência completa.";
  }
  return "Modo guiado: oriente um teste por vez, explique o objetivo e aguarde o resultado antes de indicar o próximo.";
}

function buildSystem(mode: string, cases: Record<string, unknown>[]) {
  return `${SYSTEM_PROMPT}\n\n${mode}\n\nBASE DE DEFEITOS — CASOS SEMELHANTES:\n${JSON.stringify(cases)}\n\nUse os casos apenas como referência. Se nenhum caso for relevante, informe isso.`;
}

async function callOpenAI(
  apiKey: string, model: string, system: string, message: string,
  history: Array<{ role: string; text: string }>,
) {
  const response = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: system },
        ...history.map((item) => ({ role: item.role, content: item.text })),
        { role: "user", content: message },
      ],
      temperature: 0.25,
    }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload?.error?.message || `OpenAI retornou HTTP ${response.status}.`);
  return String(payload?.choices?.[0]?.message?.content ?? "").trim();
}

async function callDeepSeek(
  apiKey: string, model: string, system: string, message: string,
  history: Array<{ role: string; text: string }>,
) {
  const response = await fetch("https://api.deepseek.com/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: system },
        ...history.map((item) => ({ role: item.role, content: item.text })),
        { role: "user", content: message },
      ],
      temperature: 0.25,
    }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload?.error?.message || `DeepSeek retornou HTTP ${response.status}.`);
  return String(payload?.choices?.[0]?.message?.content ?? "").trim();
}

async function callGemini(
  apiKey: string, model: string, system: string, message: string,
  history: Array<{ role: string; text: string }>,
) {
  const contents = [
    ...history.map((item) => ({
      role: item.role === "assistant" ? "model" : "user",
      parts: [{ text: item.text }],
    })),
    { role: "user", parts: [{ text: message }] },
  ];
  const response = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: system }] },
        contents,
        generationConfig: { temperature: 0.25, maxOutputTokens: 1800 },
      }),
    },
  );
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload?.error?.message || `Gemini retornou HTTP ${response.status}.`);
  }
  return (payload?.candidates?.[0]?.content?.parts ?? [])
    .map((part: { text?: string }) => part.text ?? "")
    .join("\n").trim();
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: corsHeaders });
  if (req.method !== "POST") return json({ success: false, error: "Método não permitido." }, 405);

  try {
    const supabaseUrl = Deno.env.get("SUPABASE_URL");
    const anonKey = Deno.env.get("SUPABASE_ANON_KEY");
    if (!supabaseUrl || !anonKey) {
      return json({ success: false, error: "Configuração do Supabase ausente." }, 500);
    }

    const authorization = req.headers.get("Authorization") || "";
    if (!authorization.startsWith("Bearer ")) {
      return json({ success: false, error: "Autenticação necessária." }, 401);
    }

    const supabase = createClient(supabaseUrl, anonKey, {
      global: { headers: { Authorization: authorization } },
      auth: { persistSession: false, autoRefreshToken: false },
    });
    const token = authorization.slice("Bearer ".length);
    const { data: authData, error: authError } = await supabase.auth.getUser(token);
    if (authError || !authData.user) {
      return json({ success: false, error: "Sessão inválida ou expirada." }, 401);
    }

    const body = await req.json().catch(() => ({})) as Record<string, unknown>;
    const action = cleanText(body.action || "chat", 40);

    // A gravação só acontece quando a interface envia explicitamente esta ação.
    if (action === "register_defect") {
      const input = (body.defect || {}) as DefectInput;
      const record = {
        category: cleanText(input.category, 120),
        model: cleanText(input.model, 180),
        symptom: cleanText(input.symptom, 3000),
        component: cleanText(input.component, 500),
        solution: cleanText(input.solution, 4000),
      };
      if (!record.category || !record.model || !record.symptom || !record.solution) {
        return json({ success: false, error: "Informe categoria, modelo, sintoma e solução." }, 400);
      }
      const { data, error } = await supabase.from("knowledge_base")
        .insert(record)
        .select("id, category, model, symptom, component, solution, created_at")
        .single();
      if (error) {
        console.error("knowledge_base insert:", error.message);
        return json({ success: false, error: "Não foi possível registrar. Verifique a permissão da Base de Defeitos." }, 403);
      }
      return json({ success: true, action, record: data });
    }

    if (action !== "chat") return json({ success: false, error: "Ação não reconhecida." }, 400);

    const message = cleanText(body.message, 12000);
    if (!message) return json({ success: false, error: "Digite uma mensagem." }, 400);

    const providerRaw = cleanText(body.provider || "gemini", 30).toLowerCase();
    const provider = ["openai", "gemini", "deepseek"].includes(providerRaw) ? providerRaw : "gemini";
    const mode = modeInstruction(body);
    const history = normalizeHistory(body.history);

    const { data: rows, error: queryError } = await supabase.from("knowledge_base")
      .select("id, category, model, symptom, component, solution, created_at")
      .order("id", { ascending: false })
      .limit(500);

    if (queryError) {
      console.error("knowledge_base select:", queryError.message);
      return json({ success: false, error: "Não foi possível consultar a Base de Defeitos. Verifique as permissões de leitura." }, 403);
    }

    const cases = rankCases(message, (rows || []) as Record<string, unknown>[]);
    const system = buildSystem(mode, cases);

    let answer = "";
    if (provider === "openai") {
      const key = Deno.env.get("OPENAI_API_KEY");
      if (!key) return json({ success: false, error: "OPENAI_API_KEY não configurada nos Secrets." }, 500);
      answer = await callOpenAI(key, Deno.env.get("OPENAI_MODEL") || "gpt-4.1-mini", system, message, history);
    } else if (provider === "deepseek") {
      const key = Deno.env.get("DEEPSEEK_API_KEY");
      if (!key) return json({ success: false, error: "DEEPSEEK_API_KEY não configurada nos Secrets." }, 500);
      answer = await callDeepSeek(key, Deno.env.get("DEEPSEEK_MODEL") || "deepseek-chat", system, message, history);
    } else {
      const key = Deno.env.get("GEMINI_API_KEY");
      if (!key) return json({ success: false, error: "GEMINI_API_KEY não configurada nos Secrets." }, 500);
      answer = await callGemini(key, Deno.env.get("GEMINI_MODEL") || "gemini-2.5-flash", system, message, history);
    }

    if (!answer) return json({ success: false, error: "A IA não retornou uma resposta." }, 502);

    return json({
      success: true,
      reply: answer, // compatibilidade com a interface LABTECH_MSI atual
      answer,
      provider,
      mode: cleanText(body.mode ?? body.training_mode, 50) || "guided",
      session_id: cleanText(body.session_id, 120) || null,
      user_id: authData.user.id,
      knowledge_base: {
        searched: true,
        total_available: rows?.length || 0,
        matched: cases.length,
        case_ids: cases.map((item) => item.id),
      },
    });
  } catch (error) {
    console.error("LABTECH AI error:", error);
    return json({
      success: false,
      error: error instanceof Error ? error.message : "Erro interno ao processar a mensagem.",
    }, 500);
  }
});
