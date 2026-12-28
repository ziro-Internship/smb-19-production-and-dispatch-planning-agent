(function () {
  "use strict";

  // Same-origin requests target the existing FastAPI /chat and /approve routes.
  var CHAT_ENDPOINT = "/chat";
  var APPROVE_ENDPOINT = "/approve";
  var THREAD_STORAGE_KEY = "smb19.webChat.threadId";
  var MAX_MESSAGE_LENGTH = 4000;

  var els = {
    form: document.getElementById("chat-form"),
    input: document.getElementById("message-input"),
    sendButton: document.getElementById("send-button"),
    messages: document.getElementById("messages"),
    typingIndicator: document.getElementById("typing-indicator"),
    typingText: document.getElementById("typing-text"),
    errorBanner: document.getElementById("error-banner"),
    approvalPanel: document.getElementById("approval-panel"),
    approvalSummary: document.getElementById("approval-summary"),
    approvalDetails: document.getElementById("approval-details"),
    approveButton: document.getElementById("approve-button"),
    rejectButton: document.getElementById("reject-button"),
    threadId: document.getElementById("thread-id"),
    newConversation: document.getElementById("new-conversation")
  };

  var state = {
    threadId: "",
    pendingAction: null,
    busy: false
  };

  var fallbackThreadId = null;

  function createThreadId() {
    if (
      window.crypto &&
      typeof window.crypto.randomUUID === "function"
    ) {
      return "web-" + window.crypto.randomUUID();
    }
    return (
      "web-" +
      Date.now().toString(36) +
      "-" +
      Math.random().toString(36).slice(2, 10)
    );
  }

  function persistThreadId(threadId) {
    fallbackThreadId = threadId;
    try {
      window.sessionStorage.setItem(THREAD_STORAGE_KEY, threadId);
    } catch (error) {
      // sessionStorage can be unavailable (private mode); keep the in-memory id.
    }
  }

  function loadThreadId() {
    try {
      var saved = window.sessionStorage.getItem(THREAD_STORAGE_KEY);
      if (typeof saved === "string" && saved.trim() && saved.length <= 100) {
        fallbackThreadId = saved.trim();
        return fallbackThreadId;
      }
    } catch (error) {
      // Fall back to the in-memory id below.
    }
    if (!fallbackThreadId) {
      persistThreadId(createThreadId());
    }
    return fallbackThreadId;
  }

  function updateThreadDisplay() {
    els.threadId.textContent = state.threadId;
    els.threadId.title = "Conversation thread ID: " + state.threadId;
  }

  function setLoading(visible, label) {
    els.typingIndicator.hidden = !visible;
    if (label) {
      els.typingText.textContent = label;
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    els.input.disabled = busy;
    els.sendButton.disabled = busy;
    els.newConversation.disabled = busy;
    els.approveButton.disabled = busy;
    els.rejectButton.disabled = busy;
  }

  function showError(message) {
    var text = typeof message === "string" && message.trim()
      ? message.trim()
      : "Something went wrong. Please try again.";
    els.errorBanner.textContent = text;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.textContent = "";
    els.errorBanner.hidden = true;
  }

  function scrollToLatest() {
    var last = els.messages.lastElementChild;
    if (last && typeof last.scrollIntoView === "function") {
      last.scrollIntoView({ block: "end" });
    }
  }

  function appendMessage(role, text) {
    var article = document.createElement("article");
    article.className = "message " + role;
    article.dataset.role = role;

    var label = document.createElement("div");
    label.className = "message-label";
    label.textContent = role === "user" ? "You" : role === "system" ? "System" : "Agent";

    var body = document.createElement("div");
    body.className = "message-body";
    body.textContent = text;

    article.appendChild(label);
    article.appendChild(body);
    els.messages.appendChild(article);
    scrollToLatest();
  }

  function addWelcomeMessage() {
    appendMessage(
      "assistant",
      "Hello! Send a message to get started. Simulated messages and payments " +
        "will pause here for your explicit approval before anything executes."
    );
  }

  function describeApproval(action) {
    var parts = [];
    var operation = action && typeof action.operation === "object" && action.operation !== null
      ? action.operation
      : null;
    var summary = operation && typeof operation.summary === "string"
      ? operation.summary.trim()
      : "";

    if (summary) {
      parts.push(summary);
    }
    if (typeof action.approval_reason === "string" && action.approval_reason.trim()) {
      var reason = action.approval_reason.trim();
      if (reason && reason !== summary) {
        parts.push("Reason: " + reason);
      }
    }
    if (typeof action.operation_id === "string" && action.operation_id.trim()) {
      parts.push("Operation ID: " + action.operation_id.trim());
    }
    if (!parts.length) {
      var name = typeof action.name === "string" && action.name.trim()
        ? action.name.trim()
        : "the requested action";
      parts.push("The agent requested approval for " + name + " before continuing.");
    }
    return parts.join("\n");
  }

  function clearApproval() {
    state.pendingAction = null;
    els.approvalPanel.hidden = true;
    els.approvalSummary.textContent = "";
    els.approvalDetails.textContent = "";
    els.approveButton.disabled = false;
    els.rejectButton.disabled = false;
  }

  function updateApproval(pendingAction) {
    if (!pendingAction || typeof pendingAction !== "object" || Array.isArray(pendingAction)) {
      clearApproval();
      return;
    }
    state.pendingAction = pendingAction;
    els.approvalSummary.textContent = describeApproval(pendingAction);
    try {
      els.approvalDetails.textContent = JSON.stringify(pendingAction, null, 2);
    } catch (error) {
      els.approvalDetails.textContent = "Approval details are available in the server response.";
    }
    els.approvalPanel.hidden = false;
    els.approveButton.disabled = state.busy;
    els.rejectButton.disabled = state.busy;
    scrollToLatest();
  }

  function appendAssistantReply(data) {
    var reply = typeof data.reply === "string" ? data.reply.trim() : "";
    if (reply) {
      appendMessage("assistant", reply);
      return;
    }
    if (data.pending_action) {
      appendMessage(
        "assistant",
        "This request requires human approval before it can continue. " +
          "Review the pending request below."
      );
      return;
    }
    appendMessage("assistant", "The agent returned no message.");
  }

  function formatApiError(payload, status) {
    var detail = payload && payload.detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail.trim();
    }
    if (Array.isArray(detail) && detail.length) {
      return detail
        .map(function (item) {
          if (!item || typeof item !== "object") {
            return String(item);
          }
          var message = typeof item.msg === "string" ? item.msg : "Invalid value";
          if (Array.isArray(item.loc) && item.loc.length > 1) {
            return item.loc.slice(1).join(".") + ": " + message;
          }
          return message;
        })
        .join("\n");
    }
    return "Request failed (HTTP " + status + "). Please try again.";
  }

  async function postJson(endpoint, payload) {
    var response;
    try {
      response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
    } catch (error) {
      throw new Error(
        "Could not reach the server. Make sure the FastAPI app is running and try again."
      );
    }

    var data = null;
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }

    if (!response.ok) {
      throw new Error(formatApiError(data, response.status));
    }
    if (!data || typeof data.reply !== "string") {
      throw new Error("The server returned an unexpected response.");
    }
    return data;
  }

  async function sendMessage(event) {
    event.preventDefault();
    if (state.busy) {
      return;
    }

    var message = els.input.value.trim();
    if (!message) {
      showError("Enter a message before sending.");
      els.input.focus();
      return;
    }
    if (message.length > MAX_MESSAGE_LENGTH) {
      showError("Messages cannot be longer than " + MAX_MESSAGE_LENGTH + " characters.");
      return;
    }

    var requestThreadId = state.threadId;
    clearError();
    // Keep any pending approval visible until the server confirms the new request.
    appendMessage("user", message);
    els.input.value = "";
    setBusy(true);
    setLoading(true, "Agent is thinking...");

    try {
      var data = await postJson(CHAT_ENDPOINT, {
        thread_id: requestThreadId,
        message: message
      });
      if (state.threadId !== requestThreadId) {
        return;
      }
      appendAssistantReply(data);
      updateApproval(data.pending_action);
    } catch (error) {
      if (state.threadId === requestThreadId) {
        showError(error && error.message ? error.message : "The request failed.");
      }
    } finally {
      if (state.threadId === requestThreadId) {
        setLoading(false, "Agent is thinking...");
        setBusy(false);
        els.input.focus();
      }
    }
  }

  async function submitApproval(approve) {
    var pending = state.pendingAction;
    if (!pending || state.busy) {
      return;
    }

    var requestThreadId = state.threadId;
    var payload = {
      thread_id: requestThreadId,
      approve: Boolean(approve)
    };
    if (typeof pending.operation_id === "string" && pending.operation_id.trim()) {
      payload.operation_id = pending.operation_id.trim();
    }

    clearError();
    setBusy(true);
    setLoading(true, approve ? "Submitting approval..." : "Submitting rejection...");

    try {
      var data = await postJson(APPROVE_ENDPOINT, payload);
      if (state.threadId !== requestThreadId) {
        return;
      }
      appendMessage(
        "system",
        approve
          ? "Approval submitted for the pending request."
          : "Rejection submitted for the pending request."
      );
      appendAssistantReply(data);
      updateApproval(data.pending_action);
    } catch (error) {
      if (state.threadId === requestThreadId) {
        showError(error && error.message ? error.message : "The approval request failed.");
      }
    } finally {
      if (state.threadId === requestThreadId) {
        setLoading(false, "Agent is thinking...");
        setBusy(false);
        els.input.focus();
      }
    }
  }

  function startNewConversation() {
    if (state.busy) {
      return;
    }
    clearError();
    clearApproval();
    state.threadId = createThreadId();
    persistThreadId(state.threadId);
    updateThreadDisplay();
    els.messages.replaceChildren();
    addWelcomeMessage();
    els.input.value = "";
    els.input.focus();
  }

  function initialise() {
    state.threadId = loadThreadId();
    updateThreadDisplay();
    clearError();
    clearApproval();

    els.form.addEventListener("submit", sendMessage);
    els.approveButton.addEventListener("click", function () {
      submitApproval(true);
    });
    els.rejectButton.addEventListener("click", function () {
      submitApproval(false);
    });
    els.newConversation.addEventListener("click", startNewConversation);
    els.input.focus();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initialise);
  } else {
    initialise();
  }
})();
