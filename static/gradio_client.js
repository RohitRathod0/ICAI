//#region \0rolldown/runtime.js
var e = Object.create, t = Object.defineProperty, n = Object.getOwnPropertyDescriptor, r = Object.getOwnPropertyNames, i = Object.getPrototypeOf, a = Object.prototype.hasOwnProperty, o = (e, t) => () => (t || (e((t = { exports: {} }).exports, t), e = null), t.exports), s = (e, i, o, s) => {
	if (i && typeof i == "object" || typeof i == "function") for (var c = r(i), l = 0, u = c.length, d; l < u; l++) d = c[l], !a.call(e, d) && d !== o && t(e, d, {
		get: ((e) => i[e]).bind(null, d),
		enumerable: !(s = n(i, d)) || s.enumerable
	});
	return e;
}, c = (n, r, a) => (a = n == null ? {} : e(i(n)), s(r || !n || !n.__esModule ? t(a, "default", {
	value: n,
	enumerable: !0
}) : a, n)), l = "supports-zerogpu-headers", u = !1;
function d() {
	return typeof window < "u" && typeof document < "u" && typeof window.addEventListener == "function";
}
function f(e) {
	return e.includes(".dev.") ? `https://moon-${e.split(".")[1]}.dev.spaces.huggingface.tech` : e.endsWith(".hf.space") ? "https://huggingface.co" : null;
}
function p() {
	if (!d() || u) return;
	let e = f(window.location.hostname);
	window.addEventListener("message", (t) => {
		t.data === l && t.origin === e && t.source === window.parent && (window.supports_zerogpu_headers = !0);
	}), u = !0, e && window.parent !== window && window.parent.postMessage(l, e);
}
//#endregion
//#region src/helpers/console_forward.ts
var m = "gradio-console", h = 4096, ee = 1e4, g = "[Unserializable]", _ = 100, v = 1e3, y = [
	"log",
	"info",
	"warn",
	"error",
	"debug"
], b = "https://huggingface.co", x = /^http:\/\/(localhost|127\.0\.0\.1)(:\d{1,5})?$/;
function te(e, t) {
	return typeof e == "string" ? e === b || x.test(e) ? !0 : typeof t == "string" && t.includes(".dev.") ? e === f(t) : !1 : !1;
}
function ne(e, t = {}) {
	try {
		let t = e.parent;
		if (!t || t === e) return null;
	} catch {
		return null;
	}
	let n = T(), r = "", i = null;
	f(t);
	let a = !0, o = !1, s = 0, c = 0, l = !1, u = null, d = [];
	function f(e) {
		!r && typeof e.gradio_version == "string" && (r = e.gradio_version), typeof e.untrack == "function" && (i = e.untrack);
	}
	function p(e) {
		if (!(o || !a)) {
			o = !0;
			try {
				e();
			} catch {} finally {
				o = !1;
			}
		}
	}
	function h(e, t) {
		p(() => {
			let n = Date.now(), r = i ? i(t) : t(), a = {
				seq: ++s,
				ts: n,
				level: e,
				text: E(r.text)
			};
			typeof r.stack == "string" && (a.stack = E(r.stack)), d.push(a), d.length > 100 && (c += d.length - 100, d.splice(0, d.length - 100));
		});
	}
	function g(t) {
		p(() => {
			let i = t?.data;
			if (typeof i != "object" || !i || i.protocol !== "gradio-console" || i.type !== "get") return;
			let a = e.parent;
			if (!a || t.source !== a) return;
			let o = t.origin;
			if (!te(o, e.location.hostname)) return;
			l = !0, u !== null && (clearTimeout(u), u = null), ne();
			let s = {
				protocol: m,
				version: 1,
				type: "state",
				session_id: n,
				gradio_version: r,
				dropped: c,
				entries: d.slice()
			};
			(typeof i.id == "string" || typeof i.id == "number") && (s.id = i.id), a.postMessage(s, o);
		});
	}
	function _(e) {
		let t, n, r = "";
		try {
			t = e?.error, n = e?.message, e?.filename && (r = ` (${e.filename}:${e.lineno}:${e.colno})`);
		} catch {}
		h("exception", () => t == null ? { text: (typeof n == "string" && n ? n : "Unknown error") + r } : ie([t]));
	}
	function v(e) {
		let t;
		try {
			t = e?.reason;
		} catch {
			t = void 0;
		}
		h("rejection", () => ie([t]));
	}
	let b = /* @__PURE__ */ new Map(), x = !1;
	function ne() {
		x = !0;
		for (let t of y) if (!b.has(t)) try {
			let n = e.console, r = n[t];
			if (typeof r != "function") continue;
			let i = function(...e) {
				try {
					return r.apply(this, e);
				} finally {
					x && h(t, () => ie(e));
				}
			};
			try {
				Object.defineProperty(i, "name", { value: r.name });
			} catch {}
			n[t] = i, b.set(t, {
				wrapped: i,
				original: r
			});
		} catch {}
	}
	function S() {
		x = !1;
		for (let [t, { wrapped: n, original: r }] of b) try {
			e.console[t] === n && (e.console[t] = r, b.delete(t));
		} catch {}
	}
	function C() {
		u !== null || l || !a || (u = setTimeout(() => {
			u = null, l || S();
		}, ee));
	}
	ne();
	let w = [], re = [
		["message", g],
		["error", _],
		["unhandledrejection", v],
		["load", C]
	];
	for (let [t, n] of re) try {
		e.addEventListener(t, n), w.push(() => e.removeEventListener(t, n));
	} catch {}
	try {
		e.document?.readyState === "complete" && C();
	} catch {}
	return {
		session_id: n,
		configure: f,
		uninstall() {
			a = !1, u !== null && clearTimeout(u), u = null, S();
			for (let e of w) try {
				e();
			} catch {}
		}
	};
}
var S = Symbol.for("gradio.console_forward");
function C(e = {}) {
	try {
		if (typeof window > "u" || typeof window.addEventListener != "function") return null;
		let t = window, n = t[S];
		if (n !== void 0) return n?.configure(e), n;
		let r = ne(window, e);
		return t[S] = r, r;
	} catch {
		return null;
	}
}
function w(e, t) {
	try {
		if (typeof window > "u" || typeof e != "string" || new URL(e).origin !== window.location.origin) return;
		C({ gradio_version: t });
	} catch {}
}
function re() {
	try {
		if (typeof window > "u" || f(window.location.hostname) === null) return;
		C();
	} catch {}
}
function T() {
	try {
		let e = globalThis.crypto;
		if (e && typeof e.randomUUID == "function") return e.randomUUID();
	} catch {}
	return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2) + Math.random().toString(36).slice(2);
}
function E(e) {
	return e.length > 4096 ? e.slice(0, h) : e;
}
function ie(e) {
	let t = [], n, r = !1;
	for (let i of e) {
		if (!r && i instanceof Error) {
			r = !0;
			try {
				typeof i.stack == "string" && (n = i.stack);
			} catch {}
		}
		t.push(ae(i));
	}
	let i = { text: E(t.join(" ")) };
	return n !== void 0 && (i.stack = E(n)), i;
}
function ae(e) {
	try {
		return typeof e == "string" ? e : e instanceof Error ? `${e.name}: ${e.message}` : oe(e) ?? String(e);
	} catch {
		try {
			return String(e);
		} catch {
			return g;
		}
	}
}
function oe(e) {
	let t = 0;
	return JSON.stringify(e, (e, n) => {
		if (++t > v) return "…";
		if (typeof n != "object" || !n) return n;
		if (ArrayBuffer.isView(n) || n instanceof ArrayBuffer) {
			let e = "length" in n ? n.length : n.byteLength;
			return `[${n.constructor?.name ?? "ArrayBuffer"} length ${e}]`;
		}
		if (Array.isArray(n) && n.length > _) {
			let e = n.slice(0, _);
			return e.push(`…[${n.length - _} more]`), e;
		}
		return n;
	});
}
//#endregion
//#region src/constants.ts
var D = "host", se = "queue/data", ce = "queue/join", le = "upload", ue = "login", de = "config", fe = "info", pe = "runtime", O = "sleeptime", me = "heartbeat", he = "component_server", ge = "reset", _e = "cancel", k = "app_id", ve = "This application is currently busy. Please try again. ", A = "Connection errored out. ", j = "Could not resolve app config. ", M = "Could not get space status. ", N = "Could not get API info. ", P = "Space metadata could not be loaded. ", F = "Invalid URL. A full URL path is required.", I = "Not authorized to access this space. ", L = "Invalid credentials. Could not login. ", ye = "Login credentials are required to access this space.", R = "Could not access this app (received a 401 response). If it is a private Hugging Face Space, pass a valid Hugging Face token to the `token` option of `Client.connect`. You can generate a token at https://huggingface.co/settings/tokens.", be = (e, t) => `Space "${e}" could not be accessed (received a ${t} response from the Hugging Face API). Check that the Space name is spelled correctly and that the Space exists. If the Space is private, pass a valid Hugging Face token to the \`token\` option of \`Client.connect\`. You can generate a token at https://huggingface.co/settings/tokens.`, xe = "No API information is available for this app. This can happen when the app's `/info` endpoint cannot be reached, or when the app is running a legacy version of Gradio that is not supported by this client. ", Se = "This app appears to be running a legacy version of Gradio (3.x or earlier) that communicates over WebSockets, which is not supported by this version of @gradio/client. Please upgrade the app to a newer version of Gradio, or connect to it with @gradio/client version 0.x.", z = "File system access is only available in Node.js environments", Ce = "Root URL not found in client config", we = "Error uploading file";
//#endregion
//#region src/helpers/init_helpers.ts
async function Te(e, t, n) {
	try {
		return (await (await fetch(`https://huggingface.co/api/spaces/${e}/jwt`, { headers: {
			Authorization: `Bearer ${t}`,
			...n ? { Cookie: n } : {}
		} })).json()).token || !1;
	} catch {
		return !1;
	}
}
function B(e) {
	e.hf_token && !e.token && (e.token = e.hf_token, console.warn("The `hf_token` option has been renamed to `token`. Support for `hf_token` will be removed in a future version of @gradio/client."));
}
function Ee(e) {
	let t = {};
	return e.forEach(({ api_name: e, id: n }) => {
		e && (t[e] = n);
	}), t;
}
function De(e, t, n = !1) {
	let r = new URL(t), i = new URL(e, r), a = i.hostname.endsWith(".colab-user-runtimes.internal") || i.hostname.endsWith(".codatalab-user-runtimes.internal");
	return n || a ? new URL(new URL(e, r).pathname, r).toString().replace(/\/$/, "") : i.hostname === r.hostname ? (i.protocol = r.protocol, i.host = r.host, i.toString().replace(/\/$/, "")) : e;
}
async function V(e, t = !0) {
	let n = this.options.token ? { Authorization: `Bearer ${this.options.token}` } : {};
	if (typeof window < "u" && window.gradio_config && location.origin !== "http://localhost:9876") {
		if (t && window.gradio_config.current_page && (e = e.substring(0, e.lastIndexOf("/"))), window.gradio_config.dev_mode || typeof window < "u" && window?.BUILD_MODE === "dev") {
			let t = new URL(Pe(e, de));
			this.deep_link && t.searchParams.set("deep_link", this.deep_link), this.page !== null && t.searchParams.set("page", this.page);
			let r = await H(await this.fetch(t, {
				headers: n,
				credentials: this.options.credentials ?? "same-origin"
			}), !!this.options.auth);
			r.root = e || r.root, window.gradio_config = {
				...r,
				current_page: window.gradio_config.current_page
			};
		}
		let r = { ...window.gradio_config };
		return r.root = De(r.root, location.href, r.is_colab), r;
	} else if (e) {
		let t = new URL(Pe(e, de));
		this.deep_link && t.searchParams.set("deep_link", this.deep_link), this.page !== null && t.searchParams.set("page", this.page);
		let r = await H(await this.fetch(t, {
			headers: n,
			credentials: this.options.credentials ?? "same-origin"
		}), !!this.options.auth);
		return r.root ||= e, r;
	}
	throw Error(j);
}
async function H(e, t) {
	if (e?.status === 401 && !t) {
		let t = null;
		try {
			t = await e.json();
		} catch {
			throw Error(R);
		}
		let n = t?.detail?.auth_message;
		throw Error(n || "Login credentials are required to access this space.");
	} else if (e?.status === 401 && t) throw Error(L);
	if (e?.status === 200) {
		let t = await e.json();
		return t.dependencies?.forEach((e, t) => {
			e.id === void 0 && (e.id = t);
		}), t;
	} else if (e?.status === 401) throw Error(I);
	throw Error(`${j}(received status ${e?.status} when fetching the app config)`);
}
async function Oe() {
	let { http_protocol: e, host: t } = await Ne(this.app_reference, this.options.token);
	try {
		if (this.options.auth) {
			let n = await ke(e, t, this.options.auth, this.fetch, this.options.token, this.options.credentials);
			n && this.set_cookies(n);
		}
	} catch (e) {
		throw Error(e.message);
	}
}
async function ke(e, t, n, r, i, a) {
	let o = new FormData();
	o.append("username", n?.[0]), o.append("password", n?.[1]);
	let s = {};
	i && (s.Authorization = `Bearer ${i}`);
	let c = await r(`${e}//${t}/${ue}`, {
		headers: s,
		method: "POST",
		body: o,
		credentials: a ?? "same-origin"
	});
	if (c.status === 200) return c.headers.get("set-cookie");
	throw c.status === 401 ? Error(L) : Error(P);
}
function Ae(e) {
	if (e.startsWith("http")) {
		let { protocol: t, host: n, pathname: r } = new URL(e);
		return {
			ws_protocol: t === "https:" ? "wss" : "ws",
			http_protocol: t,
			host: n + (r === "/" ? "" : r)
		};
	}
	return {
		ws_protocol: "wss",
		http_protocol: "https:",
		host: new URL(e).host
	};
}
var je = (e) => {
	let t = [];
	return e.split(/,(?=\s*[^\s=;]+=[^\s=;]+)/).forEach((e) => {
		let [n, r] = e.split(";")[0].split("=");
		n && r && t.push(`${n.trim()}=${r.trim()}`);
	}), t;
}, U = /^[a-zA-Z0-9_\-\.]+\/[a-zA-Z0-9_\-\.]+$/, Me = /.*hf\.space\/{0,1}.*$/;
async function Ne(e, t) {
	let n = {};
	t && (n.Authorization = `Bearer ${t}`);
	let r = e.trim().replace(/\/$/, "");
	if (U.test(r)) {
		let e;
		try {
			e = await fetch(`https://huggingface.co/api/spaces/${r}/${D}`, { headers: n });
		} catch {
			throw Error(P);
		}
		if (e.status === 401 || e.status === 404) throw Error(be(r, e.status));
		let t;
		try {
			t = (await e.json()).host;
		} catch {
			throw Error(P);
		}
		if (!t) throw Error(P);
		return {
			space_id: r,
			...Ae(t)
		};
	}
	if (Me.test(r)) {
		let { ws_protocol: e, http_protocol: t, host: n } = Ae(r);
		return {
			space_id: n.split("/")[0].replace(".hf.space", ""),
			ws_protocol: e,
			http_protocol: t,
			host: n
		};
	}
	return {
		space_id: !1,
		...Ae(r)
	};
}
var Pe = (...e) => {
	try {
		return e.reduce((e, t) => (e = e.replace(/\/+$/, ""), t = t.replace(/^\/+/, ""), new URL(t, e + "/").toString()));
	} catch {
		throw Error(F);
	}
};
function Fe(e, t, n) {
	let r = {
		named_endpoints: {},
		unnamed_endpoints: {}
	};
	return Object.keys(e).forEach((i) => {
		(i === "named_endpoints" || i === "unnamed_endpoints") && (r[i] = {}, Object.entries(e[i]).forEach(([e, a]) => {
			let o = a?.parameters ?? [], s = a?.returns ?? [], c = t.dependencies.find((t) => t.api_name === e || t.api_name === e.replace("/", ""))?.id || n[e.replace("/", "")] || -1, l = c === -1 ? void 0 : t.dependencies.find((e) => e.id == c), u = c === -1 ? {
				generator: !1,
				cancel: !1
			} : l?.types;
			if (l && Array.isArray(l.inputs) && l.inputs.length !== o.length) {
				let e = l.inputs.map((e) => t.components.find((t) => t.id === e)?.type);
				try {
					e.forEach((e, t) => {
						e === "state" && o.splice(t, 0, {
							component: "state",
							example: null,
							parameter_default: null,
							parameter_has_default: !0,
							parameter_name: null,
							hidden: !0
						});
					});
				} catch (e) {
					console.error(e);
				}
			}
			let d = (e, t, n, r) => ({
				...e,
				description: Le(e?.type, n),
				type: Ie(e?.type, t, n, r) || ""
			});
			r[i][e] = {
				parameters: o.map((e) => d(e, e?.component, e?.serializer, "parameter")),
				returns: s.map((e) => d(e, e?.component, e?.serializer, "return")),
				type: u,
				...a?.oauth_token ? { oauth_token: a.oauth_token } : {}
			};
		}));
	}), r;
}
function Ie(e, t, n, r) {
	if (t === "Api") return e.type;
	switch (e?.type) {
		case "string": return "string";
		case "boolean": return "boolean";
		case "number": return "number";
	}
	if (n === "JSONSerializable" || n === "StringSerializable") return "any";
	if (n === "ListStringSerializable") return "string[]";
	if (t === "Image") return r === "parameter" ? "Blob | File | Buffer" : "string";
	if (n === "FileSerializable") return e?.type === "array" ? r === "parameter" ? "(Blob | File | Buffer)[]" : "{ name: string; data: string; size?: number; is_file?: boolean; orig_name?: string}[]" : r === "parameter" ? "Blob | File | Buffer" : "{ name: string; data: string; size?: number; is_file?: boolean; orig_name?: string}";
	if (n === "GallerySerializable") return r === "parameter" ? "[(Blob | File | Buffer), (string | null)][]" : "[{ name: string; data: string; size?: number; is_file?: boolean; orig_name?: string}, (string | null))][]";
}
function Le(e, t) {
	return t === "GallerySerializable" ? "array of [file, label] tuples" : t === "ListStringSerializable" ? "array of strings" : t === "FileSerializable" ? "array of files or single file" : e?.description;
}
function Re(e, t) {
	switch (e.msg) {
		case "send_data": return { type: "data" };
		case "send_hash": return { type: "hash" };
		case "queue_full": return {
			type: "update",
			status: {
				queue: !0,
				message: ve,
				stage: "error",
				code: e.code,
				success: e.success
			}
		};
		case "heartbeat": return { type: "heartbeat" };
		case "unexpected_error": return {
			type: "unexpected_error",
			status: {
				queue: !0,
				message: e.message,
				session_not_found: e.session_not_found,
				stage: "error",
				success: !1
			}
		};
		case "broken_connection": return {
			type: "broken_connection",
			status: {
				queue: !0,
				message: e.message,
				stage: "error",
				success: !1
			}
		};
		case "estimation": return {
			type: "update",
			status: {
				queue: !0,
				stage: t || "pending",
				code: e.code,
				size: e.queue_size,
				position: e.rank,
				eta: e.rank_eta,
				success: e.success
			}
		};
		case "progress": return {
			type: "update",
			status: {
				queue: !0,
				stage: "pending",
				code: e.code,
				progress_data: e.progress_data,
				success: e.success
			}
		};
		case "log": return {
			type: "log",
			data: e
		};
		case "process_generating": return {
			type: "generating",
			status: {
				queue: !0,
				message: e.success ? null : e.output.error,
				stage: e.success ? "generating" : "error",
				code: e.code,
				progress_data: e.progress_data,
				eta: e.average_duration,
				changed_state_ids: e.success ? e.output.changed_state_ids : void 0
			},
			data: e.success ? e.output : null
		};
		case "process_streaming": return {
			type: "streaming",
			status: {
				queue: !0,
				message: e.output.error,
				stage: "streaming",
				time_limit: e.time_limit,
				code: e.code,
				progress_data: e.progress_data,
				changed_state_ids: e.output.changed_state_ids,
				eta: e.eta
			},
			data: e.output
		};
		case "process_completed": return "error" in e.output ? {
			type: "update",
			status: {
				queue: !0,
				title: e.output.title ?? "Error",
				message: e.output.error ?? "An error occurred",
				visible: e.output.visible,
				duration: e.output.duration,
				stage: "error",
				code: e.code,
				success: e.success
			}
		} : {
			type: "complete",
			status: {
				queue: !0,
				message: e.success ? void 0 : e.output.error,
				stage: e.success ? "complete" : "error",
				code: e.code,
				progress_data: e.progress_data,
				changed_state_ids: e.success ? e.output.changed_state_ids : void 0,
				used_cache: e.used_cache,
				cache_duration: e.cache_duration,
				avg_time: e.avg_time
			},
			data: e.success ? e.output : null
		};
		case "process_starts": return {
			type: "update",
			status: {
				queue: !0,
				stage: "pending",
				code: e.code,
				size: e.rank,
				position: 0,
				success: e.success,
				eta: e.eta
			},
			original_msg: "process_starts"
		};
	}
	return {
		type: "none",
		status: {
			stage: "error",
			queue: !0
		}
	};
}
var ze = (e = [], t) => {
	let n = t ? t.parameters : [];
	if (Array.isArray(e)) return t && n.length > 0 && e.length > n.length && console.warn("Too many arguments provided for the endpoint."), e;
	let r = [], i = Object.keys(e);
	return n.forEach((t, n) => {
		if (e.hasOwnProperty(t.parameter_name)) r[n] = e[t.parameter_name];
		else if (t.parameter_has_default) r[n] = t.parameter_default;
		else throw Error(`No value provided for required parameter: ${t.parameter_name}`);
	}), i.forEach((e) => {
		if (!n.some((t) => t.parameter_name === e)) throw Error(`Parameter \`${e}\` is not a valid keyword argument. Please refer to the API for usage.`);
	}), r.forEach((e, t) => {
		if (e === void 0 && !n[t].parameter_has_default) throw Error(`No value provided for required parameter: ${n[t].parameter_name}`);
	}), r;
};
//#endregion
//#region src/utils/view_api.ts
async function Be() {
	if (this.api_info) return this.api_info;
	let { token: e } = this.options, { config: t } = this, n = {};
	if (e && (n.Authorization = `Bearer ${e}`), t) try {
		let e, r;
		if (typeof window < "u" && window.gradio_api_info) r = window.gradio_api_info;
		else {
			let i = new URL(Pe(t.root, this.api_prefix, fe));
			if (this.page !== null && i.searchParams.set("page", this.page), e = await this.fetch(i, {
				headers: n,
				credentials: this.options.credentials ?? "same-origin"
			}), !e.ok) throw Error(A);
			r = await e.json();
		}
		return "api" in r && (r = r.api), r.named_endpoints["/predict"] && !r.unnamed_endpoints[0] && (r.unnamed_endpoints[0] = r.named_endpoints["/predict"]), Fe(r, t, this.api_map);
	} catch (e) {
		throw Error("Could not get API info. " + e.message);
	}
}
//#endregion
//#region src/utils/upload_files.ts
async function Ve(e, t, n) {
	let r = {};
	this?.options?.token && (r.Authorization = `Bearer ${this.options.token}`);
	let i = 1e3, a = [], o;
	for (let s = 0; s < t.length; s += i) {
		let c = t.slice(s, s + i), l = new FormData();
		c.forEach((e) => {
			l.append("files", e);
		});
		try {
			let t = n ? `${e}${this.api_prefix}/${le}?upload_id=${n}` : `${e}${this.api_prefix}/${le}`;
			o = await this.fetch(t, {
				method: "POST",
				body: l,
				headers: r,
				credentials: this.options.credentials ?? "same-origin"
			});
		} catch (e) {
			throw Error(A + e.message);
		}
		if (!o.ok) {
			let e = await o.text();
			return { error: `HTTP ${o.status}: ${e}` };
		}
		let u = await o.json();
		u && a.push(...u);
	}
	return { files: a };
}
var He = {
	si: {
		radix: 1e3,
		unit: [
			"b",
			"kb",
			"Mb",
			"Gb",
			"Tb",
			"Pb",
			"Eb",
			"Zb",
			"Yb"
		]
	},
	iec: {
		radix: 1024,
		unit: [
			"b",
			"Kib",
			"Mib",
			"Gib",
			"Tib",
			"Pib",
			"Eib",
			"Zib",
			"Yib"
		]
	},
	jedec: {
		radix: 1024,
		unit: [
			"b",
			"Kb",
			"Mb",
			"Gb",
			"Tb",
			"Pb",
			"Eb",
			"Zb",
			"Yb"
		]
	}
};
function Ue(e, t = 1, n = "jedec") {
	e = Math.abs(e);
	let { radix: r, unit: i } = He[n] || He.jedec, a = 0;
	for (; e >= r;) e /= r, ++a;
	return `${e.toFixed(t)} ${i[a]}`;
}
//#endregion
//#region src/upload.ts
async function We(e, t, n, r) {
	let i = (Array.isArray(e) ? e : [e]).map((e) => e.blob), a = i.filter((e) => e.size > (r ?? Infinity));
	if (a.length) throw Error(`File(s) exceed the maximum allowed size of ${Ue(r || Infinity)}: ${a.map((e) => `"${e.name}"`).join(", ")}`);
	return await Promise.all(await this.upload_files(t, i, n).then(async (n) => {
		if (n.error) throw Error(n.error);
		return n.files ? n.files.map((n, r) => {
			let i = n.split("/").map((e) => encodeURIComponent(e)).join("/");
			return new W({
				...e[r],
				path: n,
				url: `${t}${this.api_prefix}/file=${i}`
			});
		}) : [];
	}));
}
async function Ge(e, t) {
	return e.map((e) => new W({
		path: e.name,
		orig_name: e.name,
		blob: e,
		size: e.size,
		mime_type: e.type,
		is_stream: t
	}));
}
var W = class {
	path;
	url;
	orig_name;
	size;
	blob;
	is_stream;
	mime_type;
	alt_text;
	b64;
	meta = { _type: "gradio.FileData" };
	constructor({ path: e, url: t, orig_name: n, size: r, blob: i, is_stream: a, mime_type: o, alt_text: s, b64: c }) {
		this.path = e, this.url = t, this.orig_name = n, this.size = r, this.blob = t ? void 0 : i, this.is_stream = a, this.mime_type = o, this.alt_text = s, this.b64 = c;
	}
}, Ke = class {
	type;
	command;
	meta;
	fileData;
	constructor(e, t) {
		this.type = "command", this.command = e, this.meta = t;
	}
}, qe = typeof process < "u" && process.versions && process.versions.node;
function Je(e, t, n) {
	for (; n.length > 1;) {
		let t = n.shift();
		if (typeof t == "string" || typeof t == "number") e = e[t];
		else throw Error("Invalid key type");
	}
	let r = n.shift();
	if (typeof r == "string" || typeof r == "number") e[r] = t;
	else throw Error("Invalid key type");
}
async function Ye(e, t = void 0, n = [], r = !1, i = void 0) {
	if (Array.isArray(e)) {
		let a = [];
		return await Promise.all(e.map(async (o, s) => {
			let c = n.slice();
			c.push(String(s));
			let l = await Ye(e[s], r ? i?.parameters[s]?.component || void 0 : t, c, !1, i);
			a = a.concat(l);
		})), a;
	} else if (globalThis.Buffer && e instanceof globalThis.Buffer || e instanceof Blob) return [{
		path: n,
		blob: e instanceof Blob ? e : new Blob([e]),
		type: t
	}];
	else if (typeof e == "object" && e) {
		let t = [];
		for (let r of Object.keys(e)) {
			let a = [...n, r], o = e[r];
			t = t.concat(await Ye(o, void 0, a, !1, i));
		}
		return t;
	}
	return [];
}
function Xe(e, t) {
	let n = t?.dependencies?.find((t) => t.id == e)?.queue;
	return n == null ? !t.enable_queue : !n;
}
function Ze(e, t) {
	return new Promise((n, r) => {
		let i = new MessageChannel();
		i.port1.onmessage = (({ data: e }) => {
			i.port1.close(), n(e);
		}), window.parent.postMessage(e, t, [i.port2]);
	});
}
function Qe(e) {
	if (typeof e == "string") {
		if (e.startsWith("http://") || e.startsWith("https://")) return {
			path: e,
			url: e,
			orig_name: e.split("/").pop() ?? "unknown",
			meta: { _type: "gradio.FileData" }
		};
		if (qe) return new Ke("upload_file", {
			path: e,
			name: e,
			orig_path: e
		});
	} else if (typeof File < "u" && e instanceof File) return e;
	else if (globalThis.Buffer && e instanceof globalThis.Buffer) return new Blob([e]);
	else if (e instanceof Blob) return e;
	throw Error("Invalid input: must be a URL, File, Blob, or Buffer object.");
}
function G(e, t, n, r, i = !1) {
	if (r === "input" && !i) throw Error("Invalid code path. Cannot skip state inputs for input.");
	if (r === "output" && i) return e;
	let a = [], o = 0, s = r === "input" ? t.inputs : t.outputs;
	for (let t = 0; t < s.length; t++) {
		let r = s[t];
		if (n.find((e) => e.id === r)?.type === "state") {
			if (i) if (e.length === s.length) {
				let t = e[o];
				a.push(t), o++;
			} else a.push(null);
			else {
				o++;
				continue;
			}
			continue;
		} else {
			let t = e[o];
			a.push(t), o++;
		}
	}
	return a;
}
var $e = [
	"/file=",
	"/file/",
	"/stream/",
	"/proxy="
];
function et(e, t, n, r) {
	if (!r || typeof e != "object" || !e) return;
	let i = r, a = new URL(t), o = a.pathname.replace(/\/+$/, ""), s = n ? `/${n.replace(/^\/+|\/+$/g, "")}` : "", c = new Set([`${o}${s}`, s]);
	s || (c.add(`${o}/gradio_api`), c.add("/gradio_api"));
	function l(e) {
		if (typeof e != "object" || !e) return;
		let t = e;
		if (t.meta?._type === "gradio.FileData" && typeof t.url == "string") {
			let e = new URL(t.url, `${a.toString().replace(/\/$/, "")}/`), n = [...c].some((t) => $e.some((n) => e.pathname.startsWith(`${t}${n}`)));
			(e.protocol === "http:" || e.protocol === "https:") && e.origin === a.origin && n && (e.searchParams.set("__sign", i), t.url = e.toString());
		}
		for (let e of Object.values(t)) l(e);
	}
	l(e);
}
function tt(e, t) {
	for (let n of e.components || []) et(n.props?.value, e.root, e.api_prefix || "", t);
}
//#endregion
//#region __vite-browser-external
var nt = /* @__PURE__ */ o(((e, t) => {
	t.exports = {};
}));
//#endregion
//#region src/utils/handle_blob.ts
async function rt(e, t, n) {
	let r = this;
	await it(r, t);
	let i = await Ye(t, void 0, [], !0, n);
	return (await Promise.all(i.map(async ({ path: t, blob: n, type: i }) => {
		if (!n) return {
			path: t,
			type: i
		};
		let a = await r.upload_files(e, [n]);
		return {
			path: t,
			file_url: a.files && a.files[0],
			type: i,
			name: typeof File < "u" && n instanceof File ? n?.name : void 0
		};
	}))).forEach(({ path: e, file_url: n, type: r, name: i }) => {
		r === "Gallery" ? Je(t, n, e) : n && Je(t, new W({
			path: n,
			orig_name: i
		}), e);
	}), t;
}
async function it(e, t) {
	if (!(e.config?.root || e.config?.root_url)) throw Error(Ce);
	await at(e, t);
}
async function at(e, t, n = []) {
	for (let r in t) t[r] instanceof Ke ? await ot(e, t, r) : typeof t[r] == "object" && t[r] !== null && await at(e, t[r], [...n, r]);
}
async function ot(e, t, n) {
	let r = t[n], i = e.config?.root || e.config?.root_url;
	if (!i) throw Error(Ce);
	try {
		let a, o;
		if (typeof process < "u" && process.versions && process.versions.node) {
			let e = await Promise.resolve().then(() => /* @__PURE__ */ c(nt(), 1));
			o = (await Promise.resolve().then(() => /* @__PURE__ */ c(nt(), 1))).resolve(process.cwd(), r.meta.path), a = await e.readFile(o);
		} else throw Error(z);
		let s = new Blob([a], { type: "application/octet-stream" }), l = await e.upload_files(i, [s]), u = l.files && l.files[0];
		u && (t[n] = new W({
			path: u,
			orig_name: r.meta.name || ""
		}));
	} catch (e) {
		console.error(we, e);
	}
}
//#endregion
//#region src/utils/post_data.ts
async function st(e, t, n) {
	let r = { "Content-Type": "application/json" };
	this.options.token && (r.Authorization = `Bearer ${this.options.token}`);
	try {
		var i = await this.fetch(e, {
			method: "POST",
			body: JSON.stringify(t),
			headers: {
				...r,
				...n
			},
			credentials: this.options.credentials ?? "same-origin"
		});
	} catch {
		return [{ error: A }, 500];
	}
	let a, o;
	try {
		a = await i.json(), o = i.status;
	} catch (e) {
		a = { error: `Could not parse server response: ${e}` }, o = 500;
	}
	return [a, o];
}
//#endregion
//#region src/utils/predict.ts
async function ct(e, t = {}) {
	let n = !1, r = !1;
	if (!this.config) throw Error("Could not resolve app config");
	if (typeof e == "number") this.config.dependencies.find((t) => t.id == e);
	else {
		let t = e.replace(/^\//, "");
		this.config.dependencies.find((e) => e.id == this.api_map[t]);
	}
	let i = this.submit(e, t, null, null, !0), a;
	for await (let e of i) {
		if (e.type === "data" && (n = !0, a = e, r)) return a;
		if (e.type === "status") {
			if (e.stage === "error") {
				let { message: t, ...n } = e, r = Error((typeof t == "string" ? t : t && JSON.stringify(t)) || "An unknown error occurred while making a prediction.");
				throw Object.assign(r, n), r;
			}
			if (e.stage === "complete" && (r = !0, n)) return a;
		}
	}
	return a;
}
//#endregion
//#region src/helpers/spaces.ts
async function K(e, t, n) {
	let r = t === "subdomain" ? `https://huggingface.co/api/spaces/by-subdomain/${e}` : `https://huggingface.co/api/spaces/${e}`, i, a;
	try {
		if (i = await fetch(r), a = i.status, a !== 200) throw Error();
		i = await i.json();
	} catch {
		n({
			status: "error",
			load_status: "error",
			message: M,
			detail: "NOT_FOUND"
		});
		return;
	}
	if (!i || a !== 200) return;
	let { runtime: { stage: o }, id: s } = i;
	switch (o) {
		case "STOPPED":
		case "SLEEPING":
			n({
				status: "sleeping",
				load_status: "pending",
				message: "Space is asleep. Waking it up...",
				detail: o
			}), setTimeout(() => {
				K(e, t, n);
			}, 1e3);
			break;
		case "PAUSED":
			n({
				status: "paused",
				load_status: "error",
				message: "This space has been paused by the author. If you would like to try this demo, consider duplicating the space.",
				detail: o,
				discussions_enabled: await dt(s)
			});
			break;
		case "RUNNING":
		case "RUNNING_BUILDING":
			n({
				status: "running",
				load_status: "complete",
				message: "Space is running.",
				detail: o
			});
			break;
		case "BUILDING":
			n({
				status: "building",
				load_status: "pending",
				message: "Space is building...",
				detail: o
			}), setTimeout(() => {
				K(e, t, n);
			}, 1e3);
			break;
		case "APP_STARTING":
			n({
				status: "starting",
				load_status: "pending",
				message: "Space is starting...",
				detail: o
			}), setTimeout(() => {
				K(e, t, n);
			}, 1e3);
			break;
		default:
			n({
				status: "space_error",
				load_status: "error",
				message: "This space is experiencing an issue.",
				detail: o,
				discussions_enabled: await dt(s)
			});
			break;
	}
}
var lt = async (e, t) => {
	let n = 0;
	return new Promise((r) => {
		K(e, U.test(e) ? "space_name" : "subdomain", (i) => {
			t(i), i.status === "running" || i.status === "error" || i.status === "paused" || i.status === "space_error" ? r() : (i.status === "sleeping" || i.status === "building") && (n < 12 ? (n++, setTimeout(() => {
				lt(e, t).then(r);
			}, 5e3)) : r());
		});
	});
}, ut = /^(?=[^]*\b[dD]iscussions{0,1}\b)(?=[^]*\b[dD]isabled\b)[^]*$/;
async function dt(e) {
	try {
		let t = await fetch(`https://huggingface.co/api/spaces/${e}/discussions`, { method: "HEAD" }), n = t.headers.get("x-error-message");
		return !(!t.ok || n && ut.test(n));
	} catch {
		return !1;
	}
}
async function ft(e, t) {
	let n = {};
	t && (n.Authorization = `Bearer ${t}`);
	try {
		let t = await fetch(`https://huggingface.co/api/spaces/${e}/${pe}`, { headers: n });
		if (t.status !== 200) throw Error("Space hardware could not be obtained.");
		let { hardware: r } = await t.json();
		return r.current;
	} catch (e) {
		throw Error(e.message);
	}
}
async function pt(e, t, n) {
	let r = {};
	n && (r.Authorization = `Bearer ${n}`);
	let i = { seconds: t };
	try {
		let t = await fetch(`https://huggingface.co/api/spaces/${e}/${O}`, {
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				...r
			},
			body: JSON.stringify(i)
		});
		if (t.status !== 200) throw Error("Could not set sleep timeout on duplicated Space. Please visit *ADD HF LINK TO SETTINGS* to set a timeout manually to reduce billing charges.");
		return await t.json();
	} catch (e) {
		throw Error(e.message);
	}
}
var mt = [
	"cpu-basic",
	"cpu-upgrade",
	"cpu-xl",
	"t4-small",
	"t4-medium",
	"a10g-small",
	"a10g-large",
	"a10g-largex2",
	"a10g-largex4",
	"a100-large",
	"zero-a10g",
	"h100",
	"h100x8"
];
//#endregion
//#region src/utils/duplicate.ts
async function ht(e, t) {
	B(t);
	let { token: n, private: r, hardware: i, timeout: a, auth: o } = t;
	if (i && !mt.includes(i)) throw Error(`Invalid hardware type provided. Valid types are: ${mt.map((e) => `"${e}"`).join(",")}.`);
	let { http_protocol: s, host: c } = await Ne(e, n), l = null;
	if (o) {
		let e = await ke(s, c, o, fetch, void 0, t.credentials);
		e && (l = je(e));
	}
	let u = {
		Authorization: `Bearer ${n}`,
		"Content-Type": "application/json",
		...l ? { Cookie: l.join("; ") } : {}
	}, d = (await (await fetch("https://huggingface.co/api/whoami-v2", { headers: u })).json()).name, f = e.split("/")[1], p = { repository: `${d}/${f}` };
	r && (p.private = !0);
	let m;
	try {
		i || (m = await ft(e, n));
	} catch (e) {
		throw Error(P + e.message);
	}
	p.hardware = i || m || "cpu-basic";
	try {
		let r = await fetch(`https://huggingface.co/api/spaces/${e}/duplicate`, {
			method: "POST",
			headers: u,
			body: JSON.stringify(p)
		});
		if (r.status === 409) try {
			return await En.connect(`${d}/${f}`, t);
		} catch (e) {
			throw console.error("Failed to connect Client instance:", e), e;
		}
		else if (r.status !== 200) throw Error(r.statusText);
		let i = await r.json();
		return await pt(`${d}/${f}`, a || 300, n), await En.connect(gt(i.url), t);
	} catch (e) {
		throw Error(e);
	}
}
function gt(e) {
	let t = e.match(/https:\/\/huggingface.co\/spaces\/([^/]+\/[^/]+)/);
	if (t) return t[1];
}
//#endregion
//#region ../../node_modules/.pnpm/fetch-event-stream@0.1.6/node_modules/fetch-event-stream/esm/deps/jsr.io/@std/streams/0.221.0/text_line_stream.js
var _t = class extends TransformStream {
	#e = "";
	constructor(e = { allowCR: !1 }) {
		super({
			transform: (t, n) => {
				for (t = this.#e + t;;) {
					let r = t.indexOf("\n"), i = e.allowCR ? t.indexOf("\r") : -1;
					if (i !== -1 && i !== t.length - 1 && (r === -1 || r - 1 > i)) {
						n.enqueue(t.slice(0, i)), t = t.slice(i + 1);
						continue;
					}
					if (r === -1) break;
					let a = t[r - 1] === "\r" ? r - 1 : r;
					n.enqueue(t.slice(0, a)), t = t.slice(r + 1);
				}
				this.#e = t;
			},
			flush: (t) => {
				if (this.#e === "") return;
				let n = e.allowCR && this.#e.endsWith("\r") ? this.#e.slice(0, -1) : this.#e;
				t.enqueue(n);
			}
		});
	}
};
//#endregion
//#region ../../node_modules/.pnpm/fetch-event-stream@0.1.6/node_modules/fetch-event-stream/esm/utils.js
function vt(e) {
	let t = new TextDecoderStream(), n = new _t({ allowCR: !0 });
	return e.pipeThrough(t).pipeThrough(n);
}
function yt(e) {
	let t = /[:]\s*/.exec(e), n = t && t.index;
	if (n) return [e.substring(0, n), e.substring(n + t[0].length)];
}
function bt(e, t, n) {
	e.get(t) || e.set(t, n);
}
//#endregion
//#region ../../node_modules/.pnpm/fetch-event-stream@0.1.6/node_modules/fetch-event-stream/esm/mod.js
async function* xt(e, t) {
	if (!e.body) return;
	let n = vt(e.body), r, i = n.getReader(), a;
	for (;;) {
		if (t && t.aborted) return i.cancel();
		if (r = await i.read(), r.done) return;
		if (!r.value) {
			a && (yield a), a = void 0;
			continue;
		}
		let [e, n] = yt(r.value) || [];
		e === "data" ? (a ||= {}, a[e] = a[e] ? a[e] + "\n" + n : n) : e === "event" ? (a ||= {}, a[e] = n) : e === "id" ? (a ||= {}, a[e] = String(+n) === n ? +n : n) : e === "retry" && (a ||= {}, a[e] = +n || void 0);
	}
}
async function St(e, t) {
	let n = new Request(e, t);
	bt(n.headers, "Accept", "text/event-stream"), bt(n.headers, "Content-Type", "application/json");
	let r = await fetch(n);
	if (!r.ok) throw r;
	return xt(r, n.signal);
}
//#endregion
//#region src/utils/stream.ts
async function Ct() {
	let { event_callbacks: e, unclosed_events: t, pending_stream_messages: n, stream_status: r, config: i, jwt: a } = this, o = this;
	if (!i) throw Error("Could not resolve app config");
	r.open = !0;
	let s = null, c = new URLSearchParams({ session_hash: this.session_hash }).toString(), l = new URL(`${i.root}${this.api_prefix}/${se}?${c}`);
	if (a && l.searchParams.set("__sign", a), s = this.stream(l), !s) {
		console.warn("Cannot connect to SSE endpoint: " + l.toString());
		return;
	}
	s.onmessage = async function(a) {
		let s = JSON.parse(a.data);
		if (s.msg === "close_stream") {
			wt(r, o.abort_controller);
			return;
		}
		let c = s.event_id;
		if (!c) await Promise.all(Object.keys(e).map((t) => e[t](s)));
		else if (e[c] && i) {
			s.msg === "process_completed" && [
				"sse",
				"sse_v1",
				"sse_v2",
				"sse_v2.1",
				"sse_v3"
			].includes(i.protocol) && t.delete(c);
			let n = e[c];
			typeof window < "u" && typeof document < "u" && document.visibilityState !== "hidden" ? setTimeout(n, 0, s) : n(s);
		} else n[c] || (n[c] = []), n[c].push(s);
	}, s.onerror = async function(t) {
		console.error(t), await Promise.all(Object.keys(e).map((t) => e[t]({
			msg: "broken_connection",
			message: A
		})));
	};
}
function wt(e, t) {
	e && (e.open = !1, t?.abort());
}
function Tt(e, t, n) {
	e[t] ? n.data.forEach((r, i) => {
		let a = Et(i < e[t].length ? e[t][i] : null, r);
		e[t][i] = a, n.data[i] = a;
	}) : (e[t] = [], n.data.forEach((n, r) => {
		e[t][r] = n;
	}));
}
function Et(e, t) {
	return t.forEach(([t, n, r]) => {
		e = Dt(e, n, t, r);
	}), e;
}
function Dt(e, t, n, r) {
	if (t.length === 0) {
		if (n === "replace") return r;
		if (n === "append") return e + r;
		throw Error(`Unsupported action: ${n}`);
	}
	let i = e;
	for (let e = 0; e < t.length - 1; e++) i = i[t[e]];
	let a = t[t.length - 1];
	switch (n) {
		case "replace":
			i[a] = r;
			break;
		case "append":
			i[a] += r;
			break;
		case "add":
			Array.isArray(i) ? i.splice(Number(a), 0, r) : i[a] = r;
			break;
		case "delete":
			Array.isArray(i) ? i.splice(Number(a), 1) : delete i[a];
			break;
		default: throw Error(`Unknown action: ${n}`);
	}
	return e;
}
function Ot(e, t = {}) {
	let n = {
		close: () => {
			console.warn("Method not implemented.");
		},
		onerror: null,
		onmessage: null,
		onopen: null,
		readyState: 0,
		url: e.toString(),
		withCredentials: !1,
		CONNECTING: 0,
		OPEN: 1,
		CLOSED: 2,
		addEventListener: () => {
			throw Error("Method not implemented.");
		},
		dispatchEvent: () => {
			throw Error("Method not implemented.");
		},
		removeEventListener: () => {
			throw Error("Method not implemented.");
		}
	};
	return St(e, t).then(async (e) => {
		n.readyState = n.OPEN;
		try {
			for await (let t of e) n.onmessage && n.onmessage(t);
			n.readyState = n.CLOSED;
		} catch (e) {
			n.onerror && n.onerror(e), n.readyState = n.CLOSED;
		}
	}).catch((e) => {
		e?.name !== "AbortError" && console.error(e), n.onerror && n.onerror(e), n.readyState = n.CLOSED;
	}), n;
}
//#endregion
//#region src/utils/run_history.ts
var kt = "gradio:run-history:", q = `${kt}v2:`, At = `${kt}replay:v2:`, jt = `${kt}destination:v1:`, Mt = 100, Nt = 8;
function J(e, t) {
	try {
		return e();
	} catch (e) {
		return console.warn("Could not update the run history.", e), t;
	}
}
function Pt(e, t = "/gradio_api") {
	return `${e.replace(/\/+$/, "")}${t}/runs`;
}
var Ft = new Set(["tick", "load"]);
function It(e, t, n) {
	if (n == null) return !1;
	let r = t;
	for (let t = 0; t < 100 && r.trigger_after != null; t++) {
		let t = e.find((e) => e.id === r.trigger_after);
		if (!t) break;
		r = t;
	}
	let i = r.targets.filter(([e]) => e === n).map(([, e]) => e);
	return i.length > 0 && i.every((e) => Ft.has(e));
}
function Y(e) {
	if (typeof window > "u") return null;
	let t = e?.app_id;
	if (t == null || t === "") return null;
	try {
		return window.localStorage ? `${q}${t}${e?.username ? `:user:${encodeURIComponent(e.username)}` : ""}` : null;
	} catch {
		return null;
	}
}
function Lt(e) {
	let t = Y(e);
	return t ? t.replace(q, At) : null;
}
function Rt(e) {
	let t = Y(e);
	return t ? t.replace(q, jt) : null;
}
function zt(e) {
	let t = Rt(e);
	if (!t) return { type: "browser" };
	try {
		let e = JSON.parse(window.localStorage.getItem(t) || "null");
		return typeof e?.bucket_id == "string" ? e.type === "bucket" ? {
			type: "bucket",
			bucket_id: e.bucket_id
		} : {
			type: "browser",
			bucket_id: e.bucket_id
		} : { type: "browser" };
	} catch {
		return { type: "browser" };
	}
}
function Bt(e, t) {
	let n = Rt(e);
	n && (t.type === "browser" && !t.bucket_id ? window.localStorage.removeItem(n) : window.localStorage.setItem(n, JSON.stringify(t)), Yt());
}
function Vt(e) {
	try {
		let t = JSON.parse(window.localStorage.getItem(e) || "[]");
		return Array.isArray(t) && t.length && Date.parse(t[0]?.started_at) || 0;
	} catch {
		return 0;
	}
}
function Ht(e) {
	let t = Object.keys(window.localStorage).filter((e) => e.startsWith(kt)), n = [...t.filter((e) => !e.startsWith(q) && !e.startsWith(At) && !e.startsWith(jt)), ...t.filter((t) => t.startsWith(q) && t !== e).sort((e, t) => Vt(t) - Vt(e)).slice(Nt - 1)];
	for (let e of n) try {
		window.localStorage.removeItem(e), window.sessionStorage.removeItem(e.replace(q, At));
	} catch {}
}
function Ut() {
	return typeof crypto < "u" && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}
function X(e) {
	let t = /* @__PURE__ */ new WeakSet();
	try {
		return JSON.parse(JSON.stringify(e, (e, n) => {
			if (typeof n == "bigint") return n.toString();
			if (typeof n == "object" && n) {
				if (t.has(n)) return "[Circular]";
				t.add(n);
			}
			return n;
		}));
	} catch {
		return "[Unserializable value]";
	}
}
function Z(e) {
	let t = Y(e);
	if (!t) return [];
	let n;
	try {
		let e = JSON.parse(window.localStorage.getItem(t) || "[]");
		n = Array.isArray(e) ? e : [];
	} catch {
		return [];
	}
	return n.map(Gt).some(Boolean) && Q(e, n), n;
}
var Wt = (e) => e?.type === "textbox" && e.props?.type === "password";
function Gt(e) {
	let t = !1, n = (e, n) => {
		e[n] != null && (e[n] = null, t = !0);
	};
	for (let [t, r = []] of [[e.inputs, e.input_components], [e.outputs, e.output_components]]) {
		for (let e of r) Wt(e) && n(e.props, "value");
		if (!Array.isArray(t)) continue;
		let e = t.length === r.length ? r : r.filter((e) => e?.type !== "state");
		t.forEach((r, i) => {
			(Wt(e[i]) || r?.__type__ === "update" && r.type === "password") && n(t, i);
		});
	}
	return t;
}
function Q(e, t) {
	let n = Y(e);
	if (!n) return;
	let r = t.slice(0, Mt), i = !1;
	for (; r.length > 0;) try {
		window.localStorage.setItem(n, JSON.stringify(r));
		return;
	} catch {
		if (!i) {
			i = !0, Ht(n);
			continue;
		}
		r = r.slice(0, -1);
	}
	try {
		window.localStorage.removeItem(n);
	} catch {}
}
function Kt(e) {
	let t = Y(e);
	if (t) {
		try {
			window.localStorage.removeItem(t);
		} catch {}
		Yt();
	}
}
function qt(e, t) {
	Q(e, Z(e).filter((e) => e.id !== t)), Yt();
}
var Jt = "gradio:run-history-change";
function Yt() {
	if (!(typeof window > "u")) try {
		window.dispatchEvent(new Event(Jt));
	} catch {}
}
function Xt(e) {
	return typeof window > "u" ? () => {} : (window.addEventListener(Jt, e), window.addEventListener("storage", e), () => {
		window.removeEventListener(Jt, e), window.removeEventListener("storage", e);
	});
}
function Zt(e, t) {
	let n = Lt(e);
	if (n) try {
		window.sessionStorage.setItem(n, JSON.stringify(t));
	} catch {}
}
function Qt(e) {
	let t = Lt(e);
	if (!t) return null;
	try {
		let e = window.sessionStorage.getItem(t);
		return window.sessionStorage.removeItem(t), e ? JSON.parse(e) : null;
	} catch {
		return null;
	}
}
function $t(e, t) {
	let n = e.dependencies.find((e) => e.id === t.fn_index || typeof e.api_name == "string" && `/${e.api_name.replace(/^\//, "")}` === t.api_name);
	if (!n) return !1;
	let r = Array.isArray(t.inputs) ? t.inputs : Object.values(t.inputs ?? {}), i = Array.isArray(t.outputs) ? t.outputs : t.outputs === null || t.outputs === void 0 ? [] : [t.outputs], a = (t, n) => {
		for (let [r, i] of t.entries()) {
			let t = e.components.find((e) => e.id === i);
			!t || r >= n.length || t.type !== "state" && (t.props.type === "password" && n[r] === null || (t.props.value = n[r]));
		}
	};
	return a(n.inputs, r), a(n.outputs, i), !0;
}
function en(e) {
	let t = Qt(e);
	return t ? $t(e, t) : !1;
}
function tn(e) {
	if (zt(e).type === "bucket") return null;
	let t = Y(e);
	if (!t) return null;
	Ht(t);
	let n = {
		id: Ut(),
		endpoint: e.endpoint,
		api_name: e.api_name,
		fn_index: e.fn_index,
		page: `${window.location.pathname}${window.location.search}`,
		inputs: X(e.inputs),
		outputs: null,
		...e.input_components ? { input_components: X(e.input_components) } : {},
		...e.output_components ? { output_components: X(e.output_components) } : {},
		status: "running",
		started_at: (/* @__PURE__ */ new Date()).toISOString()
	};
	return Q(e, [n, ...Z(e)]), Yt(), n.id;
}
function nn(e, t, n) {
	if (!t) return;
	let r = Z(e), i = r.find((e) => e.id === t);
	i && (i.inputs = X(n), Q(e, r));
}
function rn(e, t, n) {
	if (!t) return;
	let r = Z(e), i = r.find((e) => e.id === t);
	if (!i) return;
	let a = !1;
	if (n.type === "data") i.outputs = X(n.data), sn.set(t, i.outputs);
	else if (n.type === "status" && n.original_msg === "process_starts") cn(i, n.time);
	else if (n.type === "status" && (n.stage === "generating" || n.stage === "streaming")) i.streamed = !0;
	else if (n.type === "status" && n.stage === "complete") i.status = "completed", ln(i, n), a = !0;
	else if (n.type === "status" && n.stage === "error") i.status = "failed", i.error = typeof n.message == "string" ? n.message : JSON.stringify(n.message || "Unknown error"), ln(i, n), a = !0;
	else return;
	if (a) sn.has(t) && (i.outputs = sn.get(t)), sn.delete(t), on.delete(t);
	else if (i.streamed) {
		if (Date.now() - (on.get(t) ?? 0) < an) return;
		on.set(t, Date.now()), sn.delete(t);
	}
	Q(e, r);
}
var an = 500, on = /* @__PURE__ */ new Map(), sn = /* @__PURE__ */ new Map();
function cn(e, t) {
	if (e.process_started_at) return;
	let n = t || /* @__PURE__ */ new Date();
	e.process_started_at = n.toISOString(), e.queued_ms = Math.max(0, n.getTime() - Date.parse(e.started_at));
}
function ln(e, t) {
	let n = t.time || /* @__PURE__ */ new Date();
	e.completed_at = n.toISOString(), e.duration_ms = (!e.streamed && typeof t.cache_duration == "number" && t.cache_duration >= 0 ? t.cache_duration * 1e3 : null) ?? Math.max(0, n.getTime() - Date.parse(e.process_started_at || e.started_at));
}
function un(e, t, n) {
	return J(() => It(e, t, n), !1);
}
function dn(e) {
	return J(() => Z(e), []);
}
function fn(e) {
	return J(() => zt(e), { type: "browser" });
}
function pn(e, t) {
	J(() => Bt(e, t), void 0);
}
function mn(e) {
	J(() => Kt(e), void 0);
}
function hn(e, t) {
	J(() => qt(e, t), void 0);
}
function gn(e, t) {
	J(() => Zt(e, t), void 0);
}
function _n(e) {
	return J(() => Qt(e), null);
}
function vn(e) {
	return J(() => en(e), !1);
}
function yn(e) {
	return J(() => tn(e), null);
}
function bn(e, t, n) {
	J(() => nn(e, t, n), void 0);
}
function xn(e, t, n) {
	J(() => rn(e, t, n), void 0);
}
function Sn(e) {
	return J(() => Xt(() => J(e, void 0)), () => {});
}
//#endregion
//#region src/utils/submit.ts
function Cn(e, t = {}, n, r, i, a) {
	try {
		let { token: o } = this.options, { fetch: s, app_reference: c, config: l, session_hash: u, api_info: d, api_map: p, stream_status: m, pending_stream_messages: h, pending_diff_streams: ee, event_callbacks: g, unclosed_events: _, post_data: v, options: y, api_prefix: b } = this, x = a || { "x-gradio-user": "api" }, te = this;
		if (!d) throw Error(xe);
		if (!l) throw Error("Could not resolve app config");
		let ne = l.root;
		this.open_heartbeat();
		let { fn_index: S, endpoint_info: C, dependency: w } = Tn(d, e, p, l), re = ze(t, C), T = l.protocol ?? "ws";
		if (T === "ws") throw Error(Se);
		let E = typeof w.api_name == "string" ? `/${w.api_name}` : e, ie = typeof w.api_name == "string" ? `/${w.api_name}` : `Function ${S}`, ae = (e) => {
			let t = l.components.find((t) => t.id === e);
			return t ? {
				type: t.type,
				component_class_id: t.component_class_id,
				props: D.has(e) ? {
					...t.props,
					value: null
				} : t.props
			} : null;
		}, oe = w.api_visibility === "public", D = new Set(l.components.filter((e) => e.type === "textbox" && e.props.type === "password").map((e) => e.id)), le = new Set([...w.targets.filter(([, e]) => e === "stream").map(([e]) => e), ...D]), ue = (e) => e.map((e, t) => le.has(w.inputs[t]) ? null : e), de = y.with_null_state ? w.outputs : w.outputs.filter((e) => l.components.find((t) => t.id === e)?.type !== "state"), fe = (e) => e.type === "data" && Array.isArray(e.data) ? {
			...e,
			data: e.data.map((e, t) => {
				let n = de[t], r = l.components.find((e) => e.id === n);
				return r?.type === "textbox" && e?.__type__ === "update" && "type" in e && (r.props.type = e.type, r.props.type === "password" ? D.add(n) : D.delete(n)), D.has(n) ? null : e;
			})
		} : e, pe = l.run_history !== !1 && this.options.record_history !== !1, O = {
			app_id: l.app_id,
			username: l.username
		}, me = fn(O), he = {
			...x,
			...pe && me.type === "bucket" ? { "x-gradio-history-bucket": me.bucket_id } : {}
		}, k = !pe || !oe || un(l.dependencies, w, r) ? null : yn({
			...O,
			endpoint: E,
			api_name: ie,
			fn_index: S,
			inputs: ue(G(re, w, l.components, "input", !0)),
			input_components: w.inputs.map(ae),
			output_components: w.outputs.map(ae)
		}), j = "", M, N = "", P = typeof e == "number" ? "/predict" : e, F, I = null, L = !1, ye = {}, R = typeof window < "u" && typeof document < "u" ? new URLSearchParams(window.location.search).toString() : "", be = y?.events?.reduce((e, t) => (e[t] = !0, e), {}) || {};
		function z(e) {
			xn(O, k, fe(e)), (e.type === "data" || e.type === "render") && et(e.data, ne, b, te.jwt), (i || be[e.type]) && Ae(e);
		}
		async function Ce() {
			let e = {}, t = {};
			e = { event_id: I }, t = {
				event_id: I,
				session_hash: u,
				fn_index: S
			};
			try {
				if (!l) throw Error("Could not resolve app config");
				"event_id" in t && await s(`${l.root}${b}/${_e}`, {
					headers: { "Content-Type": "application/json" },
					method: "POST",
					body: JSON.stringify(t)
				}), await s(`${l.root}${b}/${ge}`, {
					headers: { "Content-Type": "application/json" },
					method: "POST",
					body: JSON.stringify(e)
				});
			} catch {
				console.warn("The `/reset` endpoint could not be called. Subsequent endpoint results may be unreliable.");
			}
		}
		let we = async (e) => {
			await this._resolve_heartbeat(e);
		};
		async function Te(e) {
			if (!l) return;
			let t = e.render_id;
			l.components = [...l.components.filter((e) => e.props.rendered_in !== t), ...e.components], l.dependencies = [...l.dependencies.filter((e) => e.rendered_in !== t), ...e.dependencies];
			let n = l.components.some((e) => e.type === "state"), r = l.dependencies.some((e) => e.targets.some((e) => e[1] === "unload"));
			l.connect_heartbeat = n || r, await we(l), z({
				type: "render",
				data: e,
				endpoint: P,
				fn_index: S
			});
		}
		let B = this.handle_blob(l.root, re, C).then(async (e) => {
			let t = G(e, w, l.components, "input", !0);
			if (bn(O, k, ue(t || [])), F = {
				data: t || [],
				event_data: n,
				fn_index: S,
				trigger_id: r,
				...y.oauth_token && C?.oauth_token ? { oauth_token: y.oauth_token } : {}
			}, Xe(S, l)) z({
				type: "status",
				endpoint: P,
				stage: "pending",
				queue: !1,
				fn_index: S,
				time: /* @__PURE__ */ new Date()
			}), v(`${l.root}${b}/run${P.startsWith("/") ? P : `/${P}`}${R ? "?" + R : ""}`, {
				...F,
				session_hash: u
			}, he).then(async ([e, t]) => {
				let i = e.data;
				if (t == 200) z({
					type: "data",
					endpoint: P,
					fn_index: S,
					data: G(i, w, l.components, "output", y.with_null_state),
					time: /* @__PURE__ */ new Date(),
					event_data: n,
					trigger_id: r
				}), e.render_config && await Te(e.render_config), z({
					type: "status",
					endpoint: P,
					fn_index: S,
					stage: "complete",
					eta: e.average_duration,
					queue: !1,
					time: /* @__PURE__ */ new Date()
				});
				else {
					let t = e?.error === A;
					z({
						type: "status",
						stage: "error",
						endpoint: P,
						fn_index: S,
						message: e.error,
						broken: t,
						queue: !1,
						time: /* @__PURE__ */ new Date()
					});
				}
			}).catch((e) => {
				z({
					type: "status",
					stage: "error",
					message: e.message,
					endpoint: P,
					fn_index: S,
					queue: !1,
					time: /* @__PURE__ */ new Date()
				});
			});
			else if (T == "sse") {
				z({
					type: "status",
					stage: "pending",
					queue: !0,
					endpoint: P,
					fn_index: S,
					time: /* @__PURE__ */ new Date()
				});
				var i = new URLSearchParams({
					fn_index: S.toString(),
					session_hash: u
				}).toString();
				let e = new URL(`${l.root}${b}/${se}?${R ? R + "&" : ""}${i}`);
				if (this.jwt && e.searchParams.set("__sign", this.jwt), M = this.stream(e), !M) return Promise.reject(/* @__PURE__ */ Error("Cannot connect to SSE endpoint: " + e.toString()));
				M.onmessage = async function(e) {
					let { type: t, status: i, data: a } = Re(JSON.parse(e.data), ye[S]);
					if (t === "update" && i && !L) z({
						type: "status",
						endpoint: P,
						fn_index: S,
						time: /* @__PURE__ */ new Date(),
						...i
					}), i.stage === "error" && (M?.close(), H());
					else if (t === "data") {
						let [e, t] = await v(`${l.root}${b}/queue/data`, {
							...F,
							session_hash: u,
							event_id: I
						}, he);
						t !== 200 && (z({
							type: "status",
							stage: "error",
							message: A,
							queue: !0,
							endpoint: P,
							fn_index: S,
							time: /* @__PURE__ */ new Date()
						}), M?.close(), H());
					} else t === "complete" ? L = i : t === "log" ? z({
						type: "log",
						title: a.title,
						log: a.log,
						level: a.level,
						endpoint: P,
						duration: a.duration,
						visible: a.visible,
						fn_index: S
					}) : (t === "generating" || t === "streaming") && z({
						type: "status",
						time: /* @__PURE__ */ new Date(),
						...i,
						stage: i?.stage,
						queue: !0,
						endpoint: P,
						fn_index: S
					});
					a && (z({
						type: "data",
						time: /* @__PURE__ */ new Date(),
						data: G(a.data, w, l.components, "output", y.with_null_state),
						endpoint: P,
						fn_index: S,
						event_data: n,
						trigger_id: r
					}), L && (z({
						type: "status",
						time: /* @__PURE__ */ new Date(),
						...L,
						stage: i?.stage,
						queue: !0,
						endpoint: P,
						fn_index: S
					}), M?.close(), H()));
				};
			} else if (T == "sse_v1" || T == "sse_v2" || T == "sse_v2.1" || T == "sse_v3") {
				z({
					type: "status",
					stage: "pending",
					queue: !0,
					endpoint: P,
					fn_index: S,
					time: /* @__PURE__ */ new Date()
				});
				let e = "";
				typeof window < "u" && typeof document < "u" && (e = window?.location?.hostname);
				let t = f(e);
				return (typeof window < "u" && typeof document < "u" && window.parent != window && t && window.supports_zerogpu_headers ? Ze("zerogpu-headers", t) : Promise.resolve(null)).then((e) => {
					let t = {
						...he,
						...e || {}
					};
					return v(`${l.root}${b}/${ce}?${R}`, {
						...F,
						session_hash: u
					}, t);
				}).then(async ([e, t]) => {
					if (e.event_id && (N = e.event_id), t === 503) z({
						type: "status",
						stage: "error",
						message: ve,
						queue: !0,
						endpoint: P,
						fn_index: S,
						time: /* @__PURE__ */ new Date(),
						visible: !0
					}), H();
					else if (t === 422) z({
						type: "status",
						stage: "error",
						message: e.detail,
						queue: !0,
						endpoint: P,
						fn_index: S,
						code: "validation_error",
						time: /* @__PURE__ */ new Date(),
						visible: !0
					}), H();
					else if (t !== 200) {
						let t = e?.error === A;
						z({
							type: "status",
							stage: "error",
							broken: t,
							message: t ? A : e.detail || e.error,
							queue: !0,
							endpoint: P,
							fn_index: S,
							time: /* @__PURE__ */ new Date(),
							visible: !0
						}), H();
					} else {
						I = e.event_id, N = I;
						let t = async function(e) {
							try {
								let { type: t, status: n, data: r, original_msg: i } = Re(e, ye[S]);
								if (t == "heartbeat") return;
								if (t === "update" && n && !L) z({
									type: "status",
									endpoint: P,
									fn_index: S,
									time: /* @__PURE__ */ new Date(),
									original_msg: i,
									...n
								});
								else if (t === "complete") L = n;
								else if (t == "unexpected_error" || t == "broken_connection") {
									console.error("Unexpected error", n?.message);
									let e = t === "broken_connection";
									z({
										type: "status",
										stage: "error",
										message: n?.message || "An Unexpected Error Occurred!",
										queue: !0,
										endpoint: P,
										broken: e,
										session_not_found: n?.session_not_found,
										fn_index: S,
										time: /* @__PURE__ */ new Date()
									});
								} else if (t === "log") {
									z({
										type: "log",
										title: r.title,
										log: r.log,
										level: r.level,
										endpoint: P,
										duration: r.duration,
										visible: r.visible,
										fn_index: S
									});
									return;
								} else (t === "generating" || t === "streaming") && (z({
									type: "status",
									time: /* @__PURE__ */ new Date(),
									...n,
									stage: n?.stage,
									queue: !0,
									endpoint: P,
									fn_index: S
								}), r && w.connection !== "stream" && [
									"sse_v2",
									"sse_v2.1",
									"sse_v3"
								].includes(T) && Tt(ee, I, r));
								r && (z({
									type: "data",
									time: /* @__PURE__ */ new Date(),
									data: G(r.data, w, l.components, "output", y.with_null_state),
									endpoint: P,
									fn_index: S
								}), r.render_config && await Te(r.render_config), L && (z({
									type: "status",
									time: /* @__PURE__ */ new Date(),
									...L,
									stage: n?.stage,
									queue: !0,
									endpoint: P,
									fn_index: S
								}), H())), (n?.stage === "complete" || n?.stage === "error") && (g[I] && delete g[I], I in ee && delete ee[I], H());
							} catch (e) {
								console.error("Unexpected client exception", e), z({
									type: "status",
									stage: "error",
									message: "An Unexpected Error Occurred!",
									queue: !0,
									endpoint: P,
									fn_index: S,
									time: /* @__PURE__ */ new Date()
								}), [
									"sse_v2",
									"sse_v2.1",
									"sse_v3"
								].includes(T) && (wt(m, te.abort_controller), m.open = !1, H());
							}
						};
						I in h && (h[I].forEach((e) => t(e)), delete h[I]), g[I] = t, _.add(I), m.open || await this.open_stream();
					}
				});
			}
		});
		B.catch((e) => {
			z({
				type: "status",
				stage: "error",
				message: e instanceof Error ? e.message : String(e),
				queue: !Xe(S, l),
				endpoint: P,
				fn_index: S,
				time: /* @__PURE__ */ new Date()
			}), H();
		});
		let Ee = !1, De = [], V = [];
		function H() {
			for (Ee = !0; V.length > 0;) V.shift()({
				value: void 0,
				done: !0
			});
		}
		function Oe(e) {
			V.length > 0 ? V.shift()(e) : De.push(e);
		}
		function ke(e) {
			Oe(wn(e)), H();
		}
		function Ae(e) {
			Oe({
				value: e,
				done: !1
			});
		}
		function je() {
			return De.length > 0 ? Promise.resolve(De.shift()) : Ee ? Promise.resolve({
				value: void 0,
				done: !0
			}) : new Promise((e) => V.push(e));
		}
		let U = (e, t) => {
			B.then(() => {
				N && this.post_data(`${l.root}${b}/stream/${N}${e}`, t);
			}, () => {});
		}, Me = {
			[Symbol.asyncIterator]: () => Me,
			next: je,
			throw: async (e) => (ke(e), je()),
			return: async () => (H(), {
				value: void 0,
				done: !0
			}),
			cancel: Ce,
			send_chunk: (e) => {
				U("", {
					...e,
					session_hash: this.session_hash
				}), B.then(() => {
					if (!(!k || L)) try {
						let t = ue(G(e.data, w, l.components, "input", !0)), n = JSON.stringify(t);
						if (n === j) return;
						j = n, bn(O, k, t);
					} catch (e) {
						console.warn("Could not update the run history.", e);
					}
				}, () => {});
			},
			close_stream: () => {
				H(), U("/close", {});
			},
			event_id: () => N,
			wait_for_id: async () => (await B, I)
		};
		return Me;
	} catch (e) {
		throw console.error("Submit function encountered an error:", e), e;
	}
}
function wn(e) {
	return { then: (t, n) => n(e) };
}
function Tn(e, t, n, r) {
	let i, a, o;
	if (typeof t == "number") i = t, a = e.unnamed_endpoints[i], o = r.dependencies.find((e) => e.id == t);
	else {
		let s = t.replace(/^\//, "");
		i = n[s], a = e.named_endpoints[t.trim()] ?? e.named_endpoints[`/${s}`], o = r.dependencies.find((e) => e.id == n[s]);
	}
	if (typeof i != "number" || !o) {
		let e = r.dependencies.filter((e) => e.api_name).map((e) => `"/${e.api_name}"`).join(", ");
		throw Error(`No endpoint matching ${JSON.stringify(t)} was found. ` + (e ? `Valid named endpoints are: ${e}. ` : "This app exposes no named endpoints. ") + "An fn_index (number) of an existing dependency can also be used.");
	}
	return {
		fn_index: i,
		endpoint_info: a,
		dependency: o
	};
}
//#endregion
//#region src/client.ts
var En = class {
	app_reference;
	options;
	deep_link = null;
	page = null;
	config;
	api_prefix = "";
	api_info;
	api_map = {};
	session_hash = Math.random().toString(36).substring(2);
	jwt = !1;
	last_status = {};
	cookies = null;
	stream_status = { open: !1 };
	closed = !1;
	pending_stream_messages = {};
	pending_diff_streams = {};
	event_callbacks = {};
	unclosed_events = /* @__PURE__ */ new Set();
	heartbeat_event = null;
	heartbeat_controller = null;
	heartbeat_wanted = typeof window < "u" && typeof document < "u";
	abort_controller = null;
	stream_instance = null;
	current_payload;
	get_url_config(e = null) {
		if (!this.config) throw Error(j);
		e === null && (e = window.location.href);
		let t = (e) => e.replace(/^\/+|\/+$/g, ""), n = t(new URL(this.config.root).pathname), r = t(new URL(e).pathname), i;
		return i = r.startsWith(n) ? t(r.substring(n.length)) : "", this.get_page_config(i);
	}
	get_page_config(e) {
		if (!this.config) throw Error(j);
		let t = this.config;
		return e in t.page || (e = ""), {
			...t,
			current_page: e,
			layout: t.page[e].layout,
			components: t.components.filter((n) => t.page[e].components.includes(n.id)),
			dependencies: this.config.dependencies.filter((n) => t.page[e].dependencies.includes(n.id))
		};
	}
	fetch(e, t) {
		let n = new Headers(t?.headers || {});
		return this && this.cookies && n.append("Cookie", this.cookies), this && this.options.headers && new Headers(this.options.headers).forEach((e, t) => {
			n.append(t, e);
		}), fetch(e, {
			...t,
			headers: n
		});
	}
	stream(e, t) {
		let n = new Headers();
		return this && this.cookies && n.append("Cookie", this.cookies), this && this.options.headers && new Headers(this.options.headers).forEach((e, t) => {
			n.append(t, e);
		}), this && this.options.token && n.append("Authorization", `Bearer ${this.options.token}`), t || (t = new AbortController(), this.abort_controller = t), this.stream_instance = Ot(e.toString(), {
			credentials: this.options.credentials ?? "same-origin",
			headers: n,
			signal: t.signal
		}), this.stream_instance;
	}
	view_api;
	upload_files;
	upload;
	handle_blob;
	post_data;
	submit;
	predict;
	open_stream;
	resolve_config;
	resolve_cookies;
	constructor(e, t = { events: ["data"] }) {
		this.app_reference = e, this.deep_link = t.query_params?.deep_link || null, this.page = t.query_params?.page ?? null, t.events ||= ["data"], B(t), this.options = t, this.current_payload = {}, t.cookies && (this.cookies = t.cookies), this.view_api = Be.bind(this), this.upload_files = Ve.bind(this), this.handle_blob = rt.bind(this), this.post_data = st.bind(this), this.submit = Cn.bind(this), this.predict = ct.bind(this), this.open_stream = Ct.bind(this), this.resolve_config = V.bind(this), this.resolve_cookies = Oe.bind(this), this.upload = We.bind(this), this.fetch = this.fetch.bind(this), this.handle_space_success = this.handle_space_success.bind(this), this.stream = this.stream.bind(this);
	}
	async init() {
		p(), w(this.app_reference), this.options.auth && await this.resolve_cookies(), await this._resolve_config().then((e) => e?.config && this._resolve_heartbeat(e.config));
		try {
			this.api_info = await this.view_api();
		} catch (e) {
			console.error(e.message);
		}
		this.api_map = Ee(this.config?.dependencies || []);
	}
	async _resolve_heartbeat(e) {
		this.config = e, this.api_prefix = e.api_prefix || "", w(e.root, e.version), e.space_id && this.options.token && (this.jwt = await Te(e.space_id, this.options.token, this.cookies)), tt(this.config, this.jwt), this.heartbeat_wanted && this.open_heartbeat();
	}
	open_heartbeat() {
		if (this.heartbeat_wanted = !0, !this.config?.connect_heartbeat || this.heartbeat_event) return;
		let e = new URL(`${this.config.root}${this.api_prefix}/${me}/${this.session_hash}`);
		this.jwt && e.searchParams.set("__sign", this.jwt), this.heartbeat_controller = new AbortController(), this.heartbeat_event = this.stream(e, this.heartbeat_controller);
	}
	static async connect(e, t = { events: ["data"] }) {
		let n = new this(e, t);
		return t.session_hash && (n.session_hash = t.session_hash), await n.init(), n;
	}
	async reconnect() {
		let e = new URL(`${this.config.root}${this.api_prefix}/${k}`), t;
		try {
			let n = await this.fetch(e);
			if (!n.ok) throw Error();
			t = (await n.json()).app_id;
		} catch {
			return "broken";
		}
		return t === this.config.app_id ? "connected" : "changed";
	}
	close() {
		this.closed = !0, wt(this.stream_status, this.abort_controller), this.heartbeat_controller?.abort(), this.heartbeat_controller = null, this.heartbeat_event = null;
	}
	async refresh() {
		if (!this.config) throw Error(j);
		let e = await this.resolve_config(this.config.root, !1);
		if (!e) throw Error(j);
		this.config = e, this.api_prefix = e.api_prefix || "", this.api_map = Ee(e.dependencies || []), tt(this.config, this.jwt);
		try {
			this.api_info = await this.view_api();
		} catch (e) {
			console.error(N + e.message);
		}
		return this.get_url_config();
	}
	set_current_payload(e) {
		this.current_payload = e;
	}
	static async duplicate(e, t = { events: ["data"] }) {
		return ht(e, t);
	}
	async _resolve_config() {
		let { http_protocol: e, host: t, space_id: n } = await Ne(this.app_reference, this.options.token), { status_callback: r } = this.options;
		n && r && await lt(n, r);
		let i;
		try {
			let n = `${e}//${t}`;
			if (i = await this.resolve_config(n), !i) throw Error(j);
			return this.config_success(i);
		} catch (e) {
			if (n && r) K(n, U.test(n) ? "space_name" : "subdomain", this.handle_space_success);
			else throw r && r({
				status: "error",
				message: "Could not load this space.",
				load_status: "error",
				detail: "NOT_FOUND"
			}), e instanceof Error ? e : Error(String(e));
		}
	}
	async config_success(e) {
		if (this.config = e, this.api_prefix = e.api_prefix || "", e.run_history === !1 && mn({
			app_id: e.app_id,
			username: e.username
		}), this.config.auth_required) return this.prepare_return_obj();
		try {
			this.api_info = await this.view_api();
		} catch (e) {
			console.error(N + e.message);
		}
		return this.prepare_return_obj();
	}
	async handle_space_success(e) {
		if (!this) throw Error(j);
		let { status_callback: t } = this.options;
		if (t && t(e), e.status === "running") try {
			if (this.config = await this._resolve_config(), this.api_prefix = this?.config?.api_prefix || "", !this.config) throw Error(j);
			return await this.config_success(this.config);
		} catch (e) {
			throw t && t({
				status: "error",
				message: "Could not load this space.",
				load_status: "error",
				detail: "NOT_FOUND"
			}), e;
		}
	}
	async component_server(e, t, n) {
		if (!this.config) throw Error(j);
		let r = {}, { token: i } = this.options, { session_hash: a } = this;
		i && (r.Authorization = `Bearer ${this.options.token}`);
		let o, s = this.config.components.find((t) => t.id === e);
		o = s?.props?.root_url ? s.props.root_url : this.config.root;
		let c;
		if (typeof n == "object" && n && "binary" in n) {
			let r = n;
			c = new FormData();
			for (let e in r.data) e !== "binary" && c.append(e, r.data[e]);
			c.set("component_id", e.toString()), c.set("fn_name", t), c.set("session_hash", a);
		} else c = JSON.stringify({
			data: n,
			component_id: e,
			fn_name: t,
			session_hash: a
		}), r["Content-Type"] = "application/json";
		i && (r.Authorization = `Bearer ${i}`);
		try {
			let e = await this.fetch(`${o}${this.api_prefix}/${he}/`, {
				method: "POST",
				body: c,
				headers: r,
				credentials: this.options.credentials ?? "same-origin"
			});
			if (!e.ok) throw Error("Could not connect to component server: " + e.statusText);
			let t = await e.json();
			return et(t, this.config.root, this.config.api_prefix || "", this.jwt), t;
		} catch (e) {
			console.warn(e);
		}
	}
	set_cookies(e) {
		this.cookies = je(e).join("; ");
	}
	prepare_return_obj() {
		return {
			config: this.config,
			predict: this.predict,
			submit: this.submit,
			view_api: this.view_api,
			component_server: this.component_server
		};
	}
};
async function Dn(e, t = { events: ["data"] }) {
	return await En.connect(e, t);
}
async function On(e, t) {
	return await En.duplicate(e, t);
}
//#endregion
//#region src/utils/bucket_sync.ts
var kn = /^[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-][a-zA-Z0-9_./-]*$/;
function An(e) {
	return kn.test(e) ? !e.split("/").some((e) => e === "" || e === "." || e === "..") : !1;
}
function $(e, t, n) {
	let r = n ? `?${new URLSearchParams(n)}` : "", i = e.replace(/\/+$/, "");
	return i ? `${i}/gradio_api/run-history/${t}${r}` : typeof document < "u" && document.baseURI ? new URL(`gradio_api/run-history/${t}${r}`, document.baseURI).toString() : `gradio_api/run-history/${t}${r}`;
}
async function jn(e) {
	try {
		let t = await e.json();
		return typeof t?.detail == "string" ? t.detail : `${e.status}`;
	} catch {
		return `${e.status}`;
	}
}
async function Mn(e, t, n, r) {
	try {
		let i = await fetch(e, {
			credentials: "include",
			...t
		});
		return i.ok ? {
			ok: !0,
			status: i.status,
			data: r(await i.json())
		} : {
			ok: !1,
			status: i.status,
			data: n,
			detail: await jn(i)
		};
	} catch (e) {
		return {
			ok: !1,
			status: 0,
			data: n,
			detail: String(e)
		};
	}
}
async function Nn(e, t, n) {
	return An(t) ? Mn($(e, "connect"), {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(n ? {
			bucket_id: t,
			token: n
		} : { bucket_id: t })
	}, null, () => null) : {
		ok: !1,
		status: 422,
		data: null,
		detail: "invalid bucket id"
	};
}
async function Pn(e) {
	return Mn($(e, "disconnect"), {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: "{}"
	}, null, () => null);
}
async function Fn(e) {
	return Mn($(e, "buckets"), {}, [], (e) => Array.isArray(e?.buckets) ? e.buckets : []);
}
async function In(e, t) {
	return Mn($(e, "records", { bucket: t }), {}, [], (e) => Array.isArray(e?.records) ? e.records : []);
}
function Ln(e, t, n, r, i) {
	return $(e, `records/${encodeURIComponent(n)}/${encodeURIComponent(r)}/assets/${encodeURIComponent(i)}`, { bucket: t });
}
//#endregion
//#region src/index.ts
re();
//#endregion
export { En as Client, W as FileData, ye as MISSING_CREDENTIALS_MSG, vn as apply_run_history_replay, Ln as asset_url, mn as clear_run_history, Dn as client, Nn as connect_bucket, _n as consume_run_history_replay, hn as delete_run_history, Pn as disconnect_bucket, On as duplicate, f as get_zerogpu_origin, Qe as handle_file, C as initialize_console_forwarding, te as is_console_forward_origin_allowed, An as is_valid_bucket_id, In as list_bucket_records, Fn as list_user_buckets, Sn as on_run_history_change, ct as predict, Ge as prepare_files, dn as read_run_history, fn as read_run_history_storage, Pt as run_history_url, pn as set_run_history_storage, gn as stage_run_history_replay, Cn as submit, We as upload, Ve as upload_files };
