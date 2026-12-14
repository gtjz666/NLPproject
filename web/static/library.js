"use strict";

const form = document.getElementById("chatForm");
const messages = document.getElementById("messages");
const input = document.getElementById("messageInput");
const send = document.getElementById("sendButton");
const reset = document.getElementById("libraryReset");
const example = document.getElementById("libraryExample");
const empty = document.getElementById("libraryEmpty");
const statusLine = document.getElementById("libraryStatus");
const labels = { answered: "图书馆助手", clarify: "请补充信息", error: "未完成查询" };

function addMessage(question, text, status = "answered", trace = []) {
  empty.hidden = true;
  const article = document.createElement("article");
  article.className = question ? "message user" : "message";
  const metadata = document.createElement("div");
  metadata.className = `message-meta library-${status}`;
  metadata.textContent = question ? "你" : labels[status];
  const body = document.createElement("div");
  body.className = "message-body library-answer";
  body.textContent = text;
  article.append(metadata, body);
  if (trace.length) {
    const details = document.createElement("details");
    details.className = "library-trace";
    const summary = document.createElement("summary");
    summary.textContent = `工具记录（${trace.length} 次）`;
    details.append(summary);
    for (const call of trace) {
      const label = document.createElement("p");
      label.textContent = `${call.tool} · ${call.result.ok ? "成功" : "失败"}`;
      const result = document.createElement("pre");
      result.textContent = JSON.stringify({
        原始参数: call.arguments,
        查询参数: call.normalized_arguments,
        查询结果: call.result,
      }, null, 2);
      details.append(label, result);
    }
    article.append(details);
  }
  messages.append(article);
  article.scrollIntoView({ block: "nearest" });
}

function setBusy(busy, label = "") {
  send.disabled = busy;
  reset.disabled = busy;
  statusLine.textContent = label;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || send.disabled) return;
  input.value = "";
  addMessage(true, question);
  setBusy(true, "正在查询…");
  try {
    const response = await fetch("/api/library/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question }),
    });
    if (!response.ok) throw new Error("request failed");
    const payload = await response.json();
    addMessage(false, payload.answer, payload.status, payload.trace);
  } catch {
    addMessage(false, "暂时无法连接图书馆助手，请稍后重试。", "error");
  } finally {
    setBusy(false);
    input.focus();
  }
});

example.addEventListener("click", () => {
  input.value = example.textContent.trim();
  input.focus();
});

reset.addEventListener("click", async () => {
  setBusy(true, "正在重置…");
  try {
    const response = await fetch("/api/library/reset", { method: "POST" });
    if (!response.ok) throw new Error("request failed");
    messages.replaceChildren(empty);
    empty.hidden = false;
    input.value = "";
    setBusy(false, "对话已重置");
  } catch {
    setBusy(false, "重置失败，请重试");
  }
  input.focus();
});
