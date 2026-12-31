// ---- "Hugging Face login" (Models): the user's own token, kept on the PC (scripts/tools/hf_login.py). It goes to the server in the body of a request,
// never in an address or a command, and never comes back: the page only learns whether one is saved. Another part of the page asks about one model with
// api("/api/hf", { do: "check", repo: "OWNER/MODEL" }) and gets { set, ok, message }.
function paintLogin(got) {
  $("hfstate").textContent = got.set ? "· a token is saved" : "· no token saved";
  if (got.message !== undefined) {
    $("hfsaid").textContent = got.message;
    $("hfsaid").className = got.ok === false ? "bad" : "dim";
  }
}

async function loginDo(body) {
  $("hfsaid").textContent = "Asking Hugging Face …";
  try {
    paintLogin(await api("/api/hf", body));
  } catch (e) {
    $("hfsaid").textContent = e.message;
    $("hfsaid").className = "bad";
  }
}

$("hflogin").ontoggle = () => { if ($("hflogin").open) api("/api/hf").then(paintLogin).catch(e => { $("hfsaid").textContent = e.message; }); };
$("hfform").onsubmit = event => {
  event.preventDefault();
  const field = event.target.elements.token, token = field.value.trim();
  field.value = "";  // not left standing on the screen
  if (token) loginDo({ do: "save", token });
};
$("hfcheck").onclick = () => loginDo({ do: "check" });
$("hfremove").onclick = () => confirm("Remove the saved token from this PC?") && loginDo({ do: "remove" });
