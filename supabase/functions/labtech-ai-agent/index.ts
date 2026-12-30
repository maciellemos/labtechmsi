// LABTECH AI — Edge Function com integração à Base de Defeitos
// Deploy: supabase/functions/labtech-ai-agent/index.ts
// Variáveis necessárias no Supabase:
//   OPENAI_API_KEY
//   OPENAI_MODEL (opcional; padrão: gpt-4.1-mini)
// A função usa o JWT do usuário e a chave anon/public do projeto.
// Não usa nem expõe a service_role key.

import { createClient } from "https://esm.sh/@supabase/supabase-js@2";

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers":
    "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json" },
  });

type DefectInput = {
  category: string;
  model: string;
  symptom: string;
  component?: string;
  solution: string;
};

function cleanText(value: unknown, max = 4000): string {
  return typeof value === "string" ? value.trim().slice(0, max) : "";
}

function tokens(value: string): string[] {
  return [...new Set(
    value.toLocaleLowerCase("pt-BR")
      .normalize("NFD").replace(/[\u0300-\u036f]/g, "")
      .split(/[^a-z0-9]+/).filter((x) => x.length >= 3),
  )];
}

function rankCases(message: string, rows: Record<string, unknown>[]) {
  const terms = tokens(message);
  return rows.map((row) => {
    const searchable = tokens([
      row.category, row.model, row.symptom, row.component, row.solution,
    ].join(" "));
    const score = terms.reduce((sum, term) =>
      sum + (searchable.includes(term) ? 1 : 0), 0);
    return { row, score };
  }).filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8)
    .map((x) => x.row);
}

async function callModel(
  apiKey: string,
  model: string,
  message: string,
  mode: string,
  history: Array<{ role: string; text: string }>,
  cases: Record<string, unknown>[],
) {
  const system = `Você é o LABTECH AI, assistente técnico da assistência LABTECH.
Responda em português brasileiro. Seja cuidadoso, didático e tecnicamente rigoroso.
Modo solicitado: ${mode}.
Use os casos da Base de Defeitos como histórico de referência, não como verdade universal.
Diferencie claramente: caso semelhante, hipótese, teste recomendado e solução validada.
Nunca invente medições, resultados, fontes ou reparos. Não declare um aparelho sem conserto
sem análise suficiente. Oriente um teste por vez quando o técnico estiver em modo guiado.
Se os dados da base não forem suficientes, diga isso e peça a informação que falta.
Não grave dados nesta etapa de conversa; o registro é feito por uma ação explícita separada.
Casos recuperados da Base de Defeitos (dados internos):
${JSON.stringify(cases)}`;

  const messages = [
    { role: "system", content: system },
    ...history.slice(-10).filter((m) =>
      (m.role === "user" || m.role === "assistant" || m.role === "model") &&
      typeof m.text === "string"
    ).map((m) => ({
      role: m.role === "model" ? "assistant" : m.role,
      content: m.text.slice(0, 4000),
    })),
    { role: "user", content: message },
  ];

  const response = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages,
      temperature: 0.25,
    }),
  });

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload?.error?.message || `Falha no provedor de IA (${response.status}).`);
  }
  return payload?.choices?.[0]?.message?.content?.trim() || "";
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: corsHeaders });
  if (req.method !== "POST") return json({ success: false, error: "Método não permitido." }, 405);

  try {
    const supabaseUrl = Deno.env.get("SUPABASE_URL");
    const anonKey = Deno.env.get("SUPABASE_ANON_KEY");
    const openAiKey = Deno.env.get("OPENAI_API_KEY");
    const model = Deno.env.get("OPENAI_MODEL") || "gpt-4.1-mini";

    if (!supabaseUrl || !anonKey) {
      return json({ success: false, error: "Configuração Supabase ausente." }, 500);
    }
    if (!openAiKey) {
      return json({ success: false, error: "OPENAI_API_KEY não configurada nos Secrets da Edge Function." }, 500);
    }

    const authorization = req.headers.get("Authorization") || "";
    if (!authorization.startsWith("Bearer ")) {
      return json({ success: false, error: "Sessão autenticada necessária." }, 401);
    }

    // Cliente vinculado à sessão: RLS continua sendo aplicada no banco.
    const supabase = createClient(supabaseUrl, anonKey, {
      global: { headers: { Authorization: authorization } },
      auth: { persistSession: false, autoRefreshToken: false },
    });

    const { data: authData, error: authError } = await supabase.auth.getUser();
    if (authError || !authData.user) {
      return json({ success: false, error: "Sessão inválida ou expirada." }, 401);
    }

    const body = await req.json().catch(() => ({}));
    const action = cleanText(body.action || "chat", 40);

    // Ação explícita de gravação. A interface deve pedir confirmação ao técnico
    // antes de enviar action=register_defect.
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
        return json({
          success: false,
          error: "Informe categoria, modelo, sintoma e solução antes de registrar.",
        }, 400);
      }

      const { data, error } = await supabase
        .from("knowledge_base")
        .insert(record)
        .select("id, category, model, symptom, component, solution, created_at")
        .single();

      if (error) {
        return json({ success: false, error: `Não foi possível registrar: ${error.message}` }, 403);
      }
      return json({ success: true, action: "register_defect", record: data });
    }

    if (action !== "chat") {
      return json({ success: false, error: "Ação não reconhecida." }, 400);
    }

    const message = cleanText(body.message, 6000);
    if (!message) return json({ success: false, error: "Mensagem vazia." }, 400);

    // A tabela existente é reutilizada. Busca limitada para evitar contexto excessivo.
    const { data: rows, error: queryError } = await supabase
      .from("knowledge_base")
      .select("id, category, model, symptom, component, solution, created_at")
      .order("id", { ascending: false })
      .limit(500);

    if (queryError) {
      return json({
        success: false,
        error: `Falha ao consultar a Base de Defeitos: ${queryError.message}`,
      }, 403);
    }

    const cases = rankCases(message, (rows || []) as Record<string, unknown>[]);
    const mode = cleanText(body.mode || "guided", 40);
    const history = Array.isArray(body.history) ? body.history : [];
    const answer = await callModel(openAiKey, model, message, mode, history, cases);

    if (!answer) return json({ success: false, error: "O modelo não retornou uma resposta." }, 502);

    return json({
      success: true,
      answer,
      mode,
      user_id: authData.user.id,
      knowledge_base: {
        searched: true,
        total_available: rows?.length || 0,
        matched: cases.length,
        case_ids: cases.map((x) => x.id),
      },
    });
  } catch (error) {
    return json({
      success: false,
      error: error instanceof Error ? error.message : "Erro interno inesperado.",
    }, 500);
  }
});
