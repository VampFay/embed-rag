/**
 * EmbedRAG Floating Chatbot Drop-in Widget
 * Zero-dependency, SSE-enabled, responsive AI website assistant.
 */
(function () {
  const STORAGE_KEY = "embedrag_session_id";
  const API_BASE = "";

  const CHAT_ICON_SVG = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
    </svg>
  `;

  const CLOSE_ICON_SVG = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
      <polyline points="6 9 12 15 18 9"></polyline>
    </svg>
  `;

  // Helper: Secure Markdown & Syntax Formatter
  function formatMarkdown(text) {
    if (!text) return "";
    let html = text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

    // Code blocks ```code```
    html = html.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, function (_, lang, code) {
      return "<pre style='background:#1e293b;color:#f8fafc;padding:10px 12px;border-radius:8px;font-family:monospace;font-size:12px;overflow-x:auto;margin:8px 0;'><code>" + code.trim() + "</code></pre>";
    });

    // Inline code `code`
    html = html.replace(/`([^`]+)`/g, "<code style='background:#e2e8f0;padding:2px 5px;border-radius:4px;font-family:monospace;font-size:12px;color:#0f172a;'>$1</code>");

    // Bold **text**
    html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

    // Italic *text*
    html = html.replace(/\*([^\*]+)\*/g, "<em>$1</em>");

    // Markdown links [title](url)
    html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s\)]+)\)/g, "<a href='$2' target='_blank' rel='noopener noreferrer' style='color:#2563eb;text-decoration:underline;'>$1</a>");

    // Unordered lists (- item or * item)
    html = html.replace(/^\s*[-*]\s+(.*)$/gm, "<li class='embedrag-li-bullet'>$1</li>");
    html = html.replace(/(<li class='embedrag-li-bullet'>.*?<\/li>(\s*<li class='embedrag-li-bullet'>.*?<\/li>)*)/gs, "<ul style='padding-left:18px;margin:6px 0;'>$1</ul>");

    // Numbered lists (1. item)
    html = html.replace(/^\s*(\d+)\.\s+(.*)$/gm, "<li class='embedrag-li-number'>$2</li>");
    html = html.replace(/(<li class='embedrag-li-number'>.*?<\/li>(\s*<li class='embedrag-li-number'>.*?<\/li>)*)/gs, "<ol style='padding-left:18px;margin:6px 0;'>$1</ol>");

    // Paragraph breaks
    html = html.replace(/\n\n/g, "<br/><br/>").replace(/\n/g, "<br/>");
    return html;
  }

  // URL Sanitizer to prevent javascript: or data: injection
  function sanitizeUrl(url) {
    if (!url) return "#";
    const trimmed = String(url).trim();
    if (trimmed.startsWith("https://") || trimmed.startsWith("http://")) {
      return trimmed;
    }
    return "#";
  }

  class EmbedRAGWidget {
    constructor() {
      this.isOpen = false;
      this.isStreaming = false;
      this.sessionId = localStorage.getItem(STORAGE_KEY) || null;
      this.initUI();
      this.bindEvents();
      this.loadHistory();
    }

    initUI() {
      // 1. Inject Launcher Floating Button
      this.launcher = document.createElement("button");
      this.launcher.className = "embedrag-launcher";
      this.launcher.setAttribute("aria-label", "Open AcmeCloud AI Assistant");
      this.launcher.innerHTML = CHAT_ICON_SVG;
      document.body.appendChild(this.launcher);

      // 2. Inject Container Card
      this.container = document.createElement("div");
      this.container.className = "embedrag-container";
      this.container.innerHTML = `
        <div class="embedrag-header">
          <div class="embedrag-header-info">
            <div class="embedrag-avatar">
              ⚡
              <span class="embedrag-status-dot"></span>
            </div>
            <div class="embedrag-header-text">
              <h3>AcmeCloud Assistant</h3>
              <p>Powered by Supabase pgvector & OpenAI</p>
            </div>
          </div>
          <div class="embedrag-header-actions">
            <button class="embedrag-icon-btn" id="embedrag-btn-reset" title="Reset Session">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>
            </button>
            <button class="embedrag-icon-btn" id="embedrag-btn-close" title="Close Chat">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
            </button>
          </div>
        </div>

        <div class="embedrag-messages" id="embedrag-message-list">
          <!-- Chat messages dynamically rendered here -->
        </div>

        <div class="embedrag-footer">
          <div class="embedrag-quick-pills" id="embedrag-quick-pills">
            <button type="button" class="embedrag-quick-pill" data-prompt="What are your pricing tiers?">Pricing</button>
            <button type="button" class="embedrag-quick-pill" data-prompt="What is your refund policy?">Refunds</button>
            <button type="button" class="embedrag-quick-pill" data-prompt="What are the API rate limits?">Rate Limits</button>
          </div>
          <form class="embedrag-input-wrapper" id="embedrag-form">
            <input 
              type="text" 
              class="embedrag-input" 
              id="embedrag-input-box" 
              placeholder="Ask about pricing, refunds, rate limits..." 
              autocomplete="off"
            />
            <button type="submit" class="embedrag-send-btn" id="embedrag-send-btn" aria-label="Send">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>
            </button>
          </form>
          <div class="embedrag-branding">EmbedRAG · Sub-second SSE Streaming</div>
        </div>
      `;
      document.body.appendChild(this.container);

      this.messageList = this.container.querySelector("#embedrag-message-list");
      this.inputBox = this.container.querySelector("#embedrag-input-box");
      this.sendBtn = this.container.querySelector("#embedrag-send-btn");
      this.form = this.container.querySelector("#embedrag-form");
    }

    bindEvents() {
      // Toggle chat card
      this.launcher.addEventListener("click", () => this.toggleChat());
      this.container.querySelector("#embedrag-btn-close").addEventListener("click", () => this.toggleChat(false));
      
      // Close on ESC key
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && this.isOpen) {
          this.toggleChat(false);
        }
      });

      // Quick-ask pills click handlers
      this.container.querySelectorAll(".embedrag-quick-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
          const prompt = pill.getAttribute("data-prompt");
          if (prompt && !this.isStreaming) {
            this.sendMessage(prompt);
          }
        });
      });

      // Reset Session
      this.container.querySelector("#embedrag-btn-reset").addEventListener("click", () => this.resetSession());

      // Send message form
      this.form.addEventListener("submit", (e) => {
        e.preventDefault();
        const text = this.inputBox.value.trim();
        if (text && !this.isStreaming) {
          this.sendMessage(text);
          this.inputBox.value = "";
        }
      });
    }

    toggleChat(forceState) {
      this.isOpen = typeof forceState === "boolean" ? forceState : !this.isOpen;
      document.body.classList.toggle("embedrag-widget-active", this.isOpen);

      if (this.isOpen) {
        this.container.classList.add("embedrag-open");
        this.launcher.innerHTML = CLOSE_ICON_SVG;
        this.launcher.setAttribute("aria-label", "Close AcmeCloud AI Assistant");
        setTimeout(() => this.inputBox.focus(), 200);
      } else {
        this.container.classList.remove("embedrag-open");
        this.launcher.innerHTML = CHAT_ICON_SVG;
        this.launcher.setAttribute("aria-label", "Open AcmeCloud AI Assistant");
      }
    }

    resetSession() {
      if (confirm("Reset current chat conversation and start a new session?")) {
        localStorage.removeItem(STORAGE_KEY);
        this.sessionId = null;
        this.messageList.innerHTML = "";
        this.renderWelcome();
        window.dispatchEvent(new CustomEvent("embedrag:telemetry", {
          detail: { sessionId: "New Session Pending", latencyMs: 0, tokens: 0 }
        }));
      }
    }

    renderWelcome() {
      const welcomeRow = document.createElement("div");
      welcomeRow.className = "embedrag-msg-row assistant";
      welcomeRow.innerHTML = `
        <div class="embedrag-bubble">
          👋 <strong>Hello! I'm your AI Website Assistant.</strong><br/>
          I answer technical, pricing, and onboarding questions strictly grounded in our live knowledge base.
        </div>
        <div class="embedrag-starters">
          <div class="embedrag-starters-title">Suggested questions:</div>
          <button class="embedrag-chip" data-prompt="What are your pricing tiers and plans?">
            💳 What are your pricing tiers?
          </button>
          <button class="embedrag-chip" data-prompt="What is your refund policy?">
            🔄 What is your refund policy?
          </button>
          <button class="embedrag-chip" data-prompt="What are the API rate limits?">
            🛡️ What are the API rate limits?
          </button>
        </div>
      `;
      this.messageList.appendChild(welcomeRow);

      welcomeRow.querySelectorAll(".embedrag-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const prompt = chip.getAttribute("data-prompt");
          if (prompt && !this.isStreaming) {
            this.sendMessage(prompt);
          }
        });
      });
      this.scrollToBottom();
    }

    async loadHistory() {
      if (!this.sessionId) {
        this.renderWelcome();
        return;
      }

      try {
        const res = await fetch(`${API_BASE}/api/v1/sessions/${this.sessionId}`);
        if (!res.ok) {
          throw new Error("Session expired");
        }
        const data = await res.json();
        if (data.messages && data.messages.length > 0) {
          data.messages.forEach((msg) => {
            this.appendMessageBubble(msg.role, msg.content, msg.sources, {
              tokens: msg.tokens_used,
              latency: msg.latency_ms
            });
          });
          const lastMsg = data.messages[data.messages.length - 1];
          window.dispatchEvent(new CustomEvent("embedrag:telemetry", {
            detail: {
              sessionId: this.sessionId,
              latencyMs: lastMsg.latency_ms || 0,
              tokens: lastMsg.tokens_used || 0
            }
          }));
        } else {
          this.renderWelcome();
        }
      } catch (err) {
        console.warn("Could not load past session:", err);
        localStorage.removeItem(STORAGE_KEY);
        this.sessionId = null;
        this.renderWelcome();
      }
    }

    appendMessageBubble(role, content, sources = [], telemetry = null) {
      const row = document.createElement("div");
      row.className = `embedrag-msg-row ${role}`;

      const bubble = document.createElement("div");
      bubble.className = "embedrag-bubble";
      bubble.innerHTML = formatMarkdown(content);
      row.appendChild(bubble);

      // Render verified sources
      if (sources && sources.length > 0) {
        const sourcesDiv = document.createElement("div");
        sourcesDiv.className = "embedrag-sources";
        sourcesDiv.innerHTML = `<span class="embedrag-sources-label">Sources:</span>`;
        sources.forEach((src) => {
          const cleanUrl = sanitizeUrl(src.url);
          const pill = document.createElement("a");
          pill.className = "embedrag-source-pill";
          pill.href = cleanUrl;
          pill.target = "_blank";
          pill.rel = "noopener noreferrer";
          pill.innerHTML = `🔗 ${src.title || "Documentation"}`;
          sourcesDiv.appendChild(pill);
        });
        row.appendChild(sourcesDiv);
      }

      // Render micro-telemetry
      if (telemetry && (telemetry.tokens || telemetry.latency)) {
        const telemDiv = document.createElement("div");
        telemDiv.className = "embedrag-msg-telemetry";
        telemDiv.innerHTML = `<span>⚡ ${telemetry.latency}ms</span><span>·</span><span>📊 ${telemetry.tokens} tokens</span>`;
        row.appendChild(telemDiv);
      }

      this.messageList.appendChild(row);
      this.scrollToBottom();
      return { row, bubble };
    }

    async sendMessage(userText) {
      this.isStreaming = true;
      this.sendBtn.disabled = true;

      // 1. Render User Message
      this.appendMessageBubble("user", userText);

      // 2. Prepare Assistant Bubble with typing cursor
      const { row, bubble } = this.appendMessageBubble("assistant", "");
      bubble.classList.add("embedrag-typing-cursor");

      let accumulatedText = "";
      let metaReceived = null;

      try {
        const payload = {
          session_id: this.sessionId || undefined,
          message: userText,
          visitor_id: "web_visitor_" + Math.random().toString(36).substring(2, 8)
        };

        const response = await fetch(`${API_BASE}/api/v1/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });

        if (!response.ok) {
          if (response.status === 429) {
            throw new Error("Rate limit exceeded. Please wait a minute before asking more questions.");
          }
          throw new Error(`Server returned error ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop(); // Keep partial line in buffer

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith("data: ")) {
              try {
                const eventData = JSON.parse(trimmed.substring(6));
                if (eventData.type === "token") {
                  accumulatedText += eventData.content;
                  bubble.innerHTML = formatMarkdown(accumulatedText);
                  this.scrollToBottom();
                } else if (eventData.type === "meta") {
                  metaReceived = eventData;
                  if (eventData.session_id) {
                    this.sessionId = eventData.session_id;
                    localStorage.setItem(STORAGE_KEY, this.sessionId);
                  }
                } else if (eventData.type === "error") {
                  accumulatedText += `\n\n⚠️ <em>${eventData.message || "Streaming error"}</em>`;
                  bubble.innerHTML = formatMarkdown(accumulatedText);
                }
              } catch (e) {
                console.error("SSE parse error", e, trimmed);
              }
            }
          }
        }
      } catch (err) {
        accumulatedText = `⚠️ <em>Error: ${err.message}</em>`;
        bubble.innerHTML = formatMarkdown(accumulatedText);
      } finally {
        bubble.classList.remove("embedrag-typing-cursor");
        this.isStreaming = false;
        this.sendBtn.disabled = false;

        if (metaReceived) {
          if (metaReceived.sources && metaReceived.sources.length > 0) {
            const sourcesDiv = document.createElement("div");
            sourcesDiv.className = "embedrag-sources";
            sourcesDiv.innerHTML = `<span class="embedrag-sources-label">Sources:</span>`;
            metaReceived.sources.forEach((src) => {
              const cleanUrl = sanitizeUrl(src.url);
              const pill = document.createElement("a");
              pill.className = "embedrag-source-pill";
              pill.href = cleanUrl;
              pill.target = "_blank";
              pill.rel = "noopener noreferrer";
              pill.innerHTML = `🔗 ${src.title || "Documentation"}`;
              sourcesDiv.appendChild(pill);
            });
            row.appendChild(sourcesDiv);
          }

          const telemDiv = document.createElement("div");
          telemDiv.className = "embedrag-msg-telemetry";
          telemDiv.innerHTML = `<span>⚡ ${metaReceived.latency_ms}ms</span><span>·</span><span>📊 ${metaReceived.tokens} tokens</span>`;
          row.appendChild(telemDiv);

          window.dispatchEvent(new CustomEvent("embedrag:telemetry", {
            detail: {
              sessionId: metaReceived.session_id,
              latencyMs: metaReceived.latency_ms,
              tokens: metaReceived.tokens
            }
          }));
        }
        this.scrollToBottom();
      }
    }

    scrollToBottom() {
      this.messageList.scrollTop = this.messageList.scrollHeight;
    }
  }

  // Auto-initialize when DOM is ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => new EmbedRAGWidget());
  } else {
    new EmbedRAGWidget();
  }
})();
