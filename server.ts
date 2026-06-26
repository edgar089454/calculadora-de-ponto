import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

const app = express();
const PORT = 3000;

// Increase request limit for base64 images
app.use(express.json({ limit: "20mb" }));

// Initialize Gemini SDK securely on the server-side
const apiKey = process.env.GEMINI_API_KEY;
const ai = new GoogleGenAI({
  apiKey: apiKey,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// Server-side Gemini endpoint for point extraction
app.post("/api/extract", async (req, res) => {
  try {
    const { imageBase64, mimeType } = req.body;
    
    if (!imageBase64) {
      return res.status(400).json({ error: "Nenhuma imagem foi enviada." });
    }

    if (!apiKey) {
      return res.status(500).json({ 
        error: "A chave API do Gemini (GEMINI_API_KEY) não está configurada no servidor." 
      });
    }

    const imagePart = {
      inlineData: {
        mimeType: mimeType || "image/png",
        data: imageBase64,
      },
    };

    const textPart = {
      text: `Você é um especialista em leitura de cartões de ponto trabalhistas (registro de ponto).
Analise com extrema precisão a imagem do cartão de ponto fornecida.
Identifique a tabela de marcação de horários e extraia todas as linhas (dias) registradas.

Para cada dia útil ou linha preenchida na tabela, extraia:
1. 'date': A data do dia (ex: '01/10', '15/12/2026', ou o dia como estiver escrito na tabela)
2. 'entrada1': O horário de início do trabalho (ex: '08:00', '07:45')
3. 'saida1': O horário de saída para almoço/intervalo (ex: '12:00', '12:05')
4. 'entrada2': O horário de retorno do almoço/intervalo (ex: '13:00', '13:10')
5. 'saida2': O horário de término do expediente antes de horas extras adicionais se aplicável (ex: '17:00', '18:15')
6. 'entrada3': O horário de início de um terceiro período (ex: hora extra, retorno noturno) se aplicável (ex: '18:30'), caso contrário ""
7. 'saida3': O horário de saída do terceiro período (ex: término de hora extra) se aplicável (ex: '20:30'), caso contrário ""

Regras estritas:
- Horários devem ser formatados como 'HH:MM' (24 horas) se possível.
- Caso não haja anotação/registro em alguma das marcações ou a coluna esteja em branco, use string vazia "" para aquela propriedade.
- Ignore linhas de cabeçalho, rodapé ou linhas totalmente vazias.
- Não invente horários. Extraia apenas o que está de fato escrito ou impresso de forma legível.`
    };

    // Retry mechanism helper with model fallback
    const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
    const modelsToTry = ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.5-pro"];
    let attempt = 0;
    let response;

    while (true) {
      const currentModel = modelsToTry[attempt % modelsToTry.length];
      try {
        console.log(`[Gemini API] Iniciando extração com o modelo: ${currentModel} (Tentativa ${attempt + 1})`);
        response = await ai.models.generateContent({
          model: currentModel,
          contents: { parts: [imagePart, textPart] },
          config: {
            responseMimeType: "application/json",
            responseSchema: {
              type: Type.ARRAY,
              description: "Lista de linhas de ponto extraídas do cartão.",
              items: {
                type: Type.OBJECT,
                properties: {
                  date: { type: Type.STRING, description: "Data ou identificação da linha (ex: '01/10' ou '01')" },
                  entrada1: { type: Type.STRING, description: "Primeira entrada (início jornada)" },
                  saida1: { type: Type.STRING, description: "Primeira saída (almoço)" },
                  entrada2: { type: Type.STRING, description: "Segunda entrada (retorno almoço)" },
                  saida2: { type: Type.STRING, description: "Segunda saída (fim jornada)" },
                  entrada3: { type: Type.STRING, description: "Terceira entrada (opcional, início do 3º período ou hora extra)" },
                  saida3: { type: Type.STRING, description: "Terceira saída (opcional, fim do 3º período ou hora extra)" },
                },
                required: ["date", "entrada1", "saida1", "entrada2", "saida2", "entrada3", "saida3"]
              }
            }
          }
        });
        break; // Success, exit retry loop
      } catch (geminiError: any) {
        attempt++;
        const errorMsg = geminiError.message || "";
        const isTransient = errorMsg.includes("503") || 
                            errorMsg.includes("UNAVAILABLE") || 
                            errorMsg.includes("demand") || 
                            geminiError.status === 503;
        
        if (attempt < modelsToTry.length * 2 && isTransient) {
          const nextModel = modelsToTry[attempt % modelsToTry.length];
          const delay = 1000; // Small delay since we are switching models
          console.warn(`[Gemini API] Modelo ${currentModel} falhou por sobrecarga. Mudando para ${nextModel} em ${delay}ms...`);
          await wait(delay);
          continue;
        }
        throw geminiError; // Propagate permanent/exhausted errors
      }
    }

    const resultText = response.text;
    if (!resultText) {
      throw new Error("O modelo não retornou nenhum texto.");
    }

    const data = JSON.parse(resultText);
    return res.json({ success: true, lines: data });

  } catch (error: any) {
    console.error("Erro ao extrair ponto:", error);
    let userFriendlyMessage = error.message || "Erro desconhecido";
    
    if (userFriendlyMessage.includes("503") || 
        userFriendlyMessage.includes("UNAVAILABLE") || 
        userFriendlyMessage.includes("demand")) {
      userFriendlyMessage = "O serviço de inteligência artificial do Gemini está temporariamente sobrecarregado. Suas tentativas automáticas falharam. Por favor, clique novamente em 'Escolher Imagem' ou arraste o arquivo para tentar novamente em alguns instantes.";
    } else {
      userFriendlyMessage = "Ocorreu um erro ao processar a imagem do cartão de ponto: " + userFriendlyMessage;
    }

    return res.status(500).json({ 
      error: userFriendlyMessage 
    });
  }
});

// Setup Vite development server or production static serving
async function bootstrap() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on port ${PORT}`);
  });
}

bootstrap();
