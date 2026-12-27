"use strict";
// 設定（只有管理員有這個按鈕，伺服器也會擋）：目前登入的人、所有帳號、改名、改密碼、解鎖、新增帳號。
(function () {
  const $ = id => document.getElementById(id);
  const { call } = window.pitwallRecords;
  let editing = null, busy = false;  // editing：正在改哪個帳號的名稱或密碼，{ name, kind }

  // 視窗開著時，畫面中間的短提示會被蓋住，所以訊息寫在視窗裡。
  function say(message, error = false) {
    $("settings-message").textContent = message;
    $("settings-message").className = error ? "warn" : "ok";
    $("settings-message").hidden = !message;
  }
  const make = (tag, props = {}, ...children) => { const el = Object.assign(document.createElement(tag), props); el.append(...children); return el; };
  const button = (text, label, onclick) => { const el = make("button", { type: "button", className: "secondary", textContent: text, onclick }); el.setAttribute("aria-label", label); return el; };
  const showPasswords = () => $("settings").querySelectorAll("[data-password]").forEach(el => { el.type = $("settings-show").checked ? "text" : "password"; });

  function row(account) {
    const { name } = account, tags = make("span", { className: "account-tags" });
    const tag = (text, kind = "") => tags.append(make("span", { className: `tag ${kind}`, textContent: text }));
    if (account.admin) tag("管理員");
    if (account.logged_in) tag("已登入");
    if (account.locked_minutes) tag(`已鎖定，還有 ${account.locked_minutes} 分鐘`, "is-locked");
    const line = make("div", { className: "account-row" }, make("strong", { textContent: name }), tags);
    if (account.locked_minutes) line.append(button("解鎖", `解鎖 ${name}`, () => send("/api/accounts/unlock", { name }, `已解鎖 ${name}`)));
    if (editing?.name !== name) {
      const edit = kind => async () => { editing = { name, kind }; say(""); if (await load()) $("settings-list").querySelector("input")?.select(); };
      line.append(button("改名稱", `改 ${name} 的使用者名稱`, edit("name")), button("改密碼", `改 ${name} 的密碼`, edit("password")));
      return line;
    }
    const naming = editing.kind === "name";
    const input = naming ? make("input", { type: "text", autocomplete: "off", required: true, maxLength: 30, value: name })
      : make("input", { type: "password", autocomplete: "new-password", required: true, minLength: 6, maxLength: 200, placeholder: "新密碼，至少 6 個字" });
    if (!naming) input.dataset.password = "";
    input.setAttribute("aria-label", naming ? `${name} 的新使用者名稱` : `${name} 的新密碼`);
    line.append(make("form", { className: "account-edit", onsubmit: event => {
      event.preventDefault();
      if (!naming) return send("/api/accounts/password", { name, password: input.value }, `已改 ${name} 的密碼`, () => { editing = null; });
      const wanted = input.value.trim();
      send("/api/accounts/name", { name, new_name: wanted }, `已把 ${name} 改成 ${wanted}`, () => {
        editing = null;
        if ($("account").textContent === name) $("account").textContent = $("settings-user").textContent = wanted;  // 改的是自己
      });
    } }, input, make("button", { textContent: "儲存" }), button("取消", "取消修改", () => { editing = null; say(""); load(); })));
    return line;
  }

  async function load() {
    try {
      const { accounts } = await call("/api/accounts");
      $("settings-list").replaceChildren(...accounts.map(row));
      showPasswords();
      return true;
    } catch (e) { say("讀不到帳號，請再試一次", true); return false; }
  }

  async function send(path, body, done, after) {
    if (busy) return;
    busy = true;
    try { await call(path, body); after?.(); if (await load()) say(done); }
    catch (e) { say(typeof e.message === "string" && e.status === 400 ? e.message : "沒有成功，請再試一次", true); }
    finally { busy = false; }
  }

  function close() { editing = null; $("settings-list").replaceChildren(); $("settings-add").reset(); $("settings-show").checked = false; $("settings").close(); }
  $("settings-open").addEventListener("click", () => { say(""); $("settings-user").textContent = $("account").textContent; $("settings").showModal(); showPasswords(); return load(); });
  $("settings-close").addEventListener("click", close);
  $("settings").addEventListener("cancel", event => { event.preventDefault(); close(); });  // 按 Esc 也清掉打到一半的密碼
  $("settings-show").addEventListener("change", showPasswords);
  $("settings-add").addEventListener("submit", event => {
    event.preventDefault();
    const name = $("settings-name").value.trim();
    return send("/api/accounts", { name, password: $("settings-password").value }, `已新增 ${name}`, () => $("settings-add").reset());
  });
})();
