"use strict";
// 右上角的 GPU 狀態：打開網頁時查一次，之後每 30 秒查一次。網頁在背景時不查，切回來馬上查。
(function () {
  const box = document.getElementById("gpu");
  const TEXT = { connected: "GPU 已連線", failed: "GPU 連線失敗", error: "GPU 有連上，但不能用", unset: "GPU 未設定", unknown: "GPU 狀態不明" };

  function show(state, why) {
    if (box.textContent !== TEXT[state]) box.textContent = TEXT[state];
    box.className = `gpu is-${state}`;
    box.title = why || "";
  }
  async function check() {
    if (document.hidden) return;
    try {
      const response = await fetch("/api/gpu");
      if (!response.ok) throw Error(String(response.status));
      const { state, problem } = await response.json();
      show(state, problem);
      window.pitwallChat?.server(problem);
    } catch (e) { show("unknown", "連不到網站，沒辦法檢查"); }
  }

  document.addEventListener("DOMContentLoaded", check);
  document.addEventListener("visibilitychange", check);
  setInterval(check, 30000);
})();
