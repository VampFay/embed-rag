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

  // Safe localStorage helpers (handles private browsing / storage quota errors)
  function storageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function storageSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (_) {
      // Ignore storage access errors
    }
  }

  function storageRemove(key) {
    try {
      window.localStorage.removeItem(key);
    } catch (_) {
      // Ignore storage access errors
    }
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function unescapeBasicEntities(value) {
    return String(value)
      .replace(/&amp;/g, "&")
      .replace(/&#39;/g, "'")
      .replace(/&quot;/g, "\"")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">");
  }

  // URL Sanitizer: allow only http(s):// URLs or safe relative paths
  function sanitizeUrl(url) {
    if (!url) return "#";
    const trimmed = String(url).trim();
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const parsed = new URL(trimmed);
        if (parsed.protocol === "https:" || parsed.protocol === "http:") {
          return parsed.href;
        }
      } catch (_) {
        return "#";
      }
      return "#";
    }
    if (trimmed.startsWith("/") && !trimmed.startsWith("//") && !trimmed.startsWith("/\\")) {
      return trimmed;
    }
    return "#";
  }

  // Helper: Secure Markdown & Syntax Formatter
  function formatMarkdown(text) {
    if (!text) return "";
    let html = escapeHtml(text);

    // Unique sentinel prefix that cannot collide with user text
    let sentinel = "EMBEDRAGPLACEHOLDER";
    while (html.includes(sentinel)) {
      sentinel += "X";
    }
    const placeholders = [];
    const stash = (fragment) => {
      const token = `${sentinel}${placeholders.length}END`;
      placeholders.push(fragment);
      return token;
    };

    // 1. Extract fenced code blocks ```lang\ncode``` before any inline formatting
    html = html.replace(/```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g, function (_, lang, code) {
      return stash(
        `<pre style="background:#1e293b;color:#f8fafc;padding:10px 12px;border-radius:8px;font-family:monospace;font-size:12px;overflow-x:auto;margin:8px 0;"><code>${code.trim()}</code></pre>`
      );
    });

    // 2. Extract inline code `code` before bold/italic/link formatting
    html = html.replace(/`([^`]+)`/g, function (_, code) {
      return stash(
        `<code style="background:#e2e8f0;padding:2px 5px;border-radius:4px;font-family:monospace;font-size:12px;color:#0f172a;">${code}</code>`
      );
    });

    // 3. Markdown links [title](url) with strict URL scheme validation and escaped attributes
    html = html.replace(/\[([^\]]+)\]\(([^\s)]+)\)/g, function (match, label, rawHref) {
      const decodedHref = unescapeBasicEntities(rawHref);
      const safeHref = sanitizeUrl(decodedHref);
      if (safeHref === "#") {
        return label;
      }
      return stash(
        `<a href="${escapeHtml(safeHref)}" target="_blank" rel="noopener noreferrer" style="color:#2563eb;text-decoration:underline;">${label}</a>`
      );
    });

    // 4. Unordered lists (- item or * item) before italic so leading * isn't misparsed
    html = html.replace(/^\s*[-*]\s+(.*)$/gm, "<li class=\"embedrag-li-bullet\">$1</li>");
    html = html.replace(/(<li class="embedrag-li-bullet">.*?<\/li>(\s*<li class="embedrag-li-bullet">.*?<\/li>)*)/gs, "<ul style=\"padding-left:18px;margin:6px 0;\">$1</ul>");

    // 5. Numbered lists (1. item)
    html = html.replace(/^\s*\d+\.\s+(.*)$/gm, "<li class=\"embedrag-li-number\">$1</li>");
    html = html.replace(/(<li class="embedrag-li-number">.*?<\/li>(\s*<li class="embedrag-li-number">.*?<\/li>)*)/gs, "<ol style=\"padding-left:18px;margin:6px 0;\">$1</ol>");

    // 6. Bold **text**
    html = html.replace(/\*\*([\s\S]*?)\*\*/g, "<strong>$1</strong>");

    // 7. Italic *text*
    html = html.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

    // 8. Paragraph breaks
    html = html.replace(/\n\n/g, "<br/><br/>").replace(/\n/g, "<br/>");

    // 9. Restore stashed code blocks, inline code, and links verbatim
    const placeholderRegex = new RegExp(`${sentinel}(\\d+)END`, "g");
    html = html.replace(placeholderRegex, function (_, index) {
      return placeholders[Number(index)] || "";
    });

    return html;
  }

  class EmbedRAGWidget {
    constructor() {
      this.isOpen = false;
      this.isStreaming = false;
      this.sessionId = storageGet(STORAGE_KEY) || null;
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
              maxlength="1500"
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
        storageRemove(STORAGE_KEY);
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
        storageRemove(STORAGE_KEY);
        this.sessionId = null;
        this.renderWelcome();
      }
    }

    appendSources(row, sources) {
      if (!sources || sources.length === 0) return;
      const sourcesDiv = document.createElement("div");
      sourcesDiv.className = "embedrag-sources";
      const label = document.createElement("span");
      label.className = "embedrag-sources-label";
      label.textContent = "Sources:";
      sourcesDiv.appendChild(label);

      sources.forEach((src) => {
        const cleanUrl = sanitizeUrl(src.url);
        const pill = document.createElement("a");
        pill.className = "embedrag-source-pill";
        pill.href = cleanUrl;
        pill.target = "_blank";
        pill.rel = "noopener noreferrer";
        pill.textContent = `🔗 ${src.title || "Documentation"}`;
        sourcesDiv.appendChild(pill);
      });
      row.appendChild(sourcesDiv);
    }

    appendMessageBubble(role, content, sources = [], telemetry = null) {
      const row = document.createElement("div");
      row.className = `embedrag-msg-row ${role}`;

      const bubble = document.createElement("div");
      bubble.className = "embedrag-bubble";
      bubble.innerHTML = formatMarkdown(content);
      row.appendChild(bubble);

      // Render verified sources
      this.appendSources(row, sources);

      // Render micro-telemetry
      if (telemetry && (telemetry.tokens || telemetry.latency)) {
        const telemDiv = document.createElement("div");
        telemDiv.className = "embedrag-msg-telemetry";
        telemDiv.innerHTML = `<span>⚡ ${Number(telemetry.latency) || 0}ms</span><span>·</span><span>📊 ${Number(telemetry.tokens) || 0} tokens</span>`;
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
                    storageSet(STORAGE_KEY, this.sessionId);
                  }
                } else if (eventData.type === "error") {
                  accumulatedText += `\n\n⚠️ *${eventData.message || "Streaming error"}*`;
                  bubble.innerHTML = formatMarkdown(accumulatedText);
                }
              } catch (e) {
                console.error("SSE parse error", e, trimmed);
              }
            }
          }
        }
      } catch (err) {
        accumulatedText = `⚠️ *Error: ${err.message}*`;
        bubble.innerHTML = formatMarkdown(accumulatedText);
      } finally {
        bubble.classList.remove("embedrag-typing-cursor");
        this.isStreaming = false;
        this.sendBtn.disabled = false;

        if (metaReceived) {
          this.appendSources(row, metaReceived.sources);

          const telemDiv = document.createElement("div");
          telemDiv.className = "embedrag-msg-telemetry";
          telemDiv.innerHTML = `<span>⚡ ${Number(metaReceived.latency_ms) || 0}ms</span><span>·</span><span>📊 ${Number(metaReceived.tokens) || 0} tokens</span>`;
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
