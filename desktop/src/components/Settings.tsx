/**
 * Settings: the model, the backends behind it, and how the agent behaves.
 *
 * The forms here are *generated*. The agent sends the JSON schema of each
 * config section — the same schema that validates the file on disk — and this
 * renders a control per field from its type, bounds and description. Adding a
 * setting in Python makes it appear here with the right widget and the right
 * help text, because there is no second copy of that knowledge to drift.
 *
 * Providers get a hand-written editor instead, and that asymmetry is the point:
 * a dict of credentialed backends with a default, fallbacks and role routing is
 * not a form, it is a small application, and pretending otherwise produces the
 * kind of settings page where nobody can tell which model is actually running.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import type {
  ConfigSection,
  FieldSchema,
  ProviderRow,
  Providers,
  ProviderType,
} from "../api/client";

type Api = {
  get: <T>(route: string, params?: Record<string, string>) => Promise<T>;
  post: <T>(route: string, body: unknown) => Promise<T>;
};

type Tab = "model" | "providers" | string;

export function SettingsDialog({
  api,
  onClose,
  initialTab = "model",
}: {
  api: Api;
  onClose: () => void;
  initialTab?: Tab;
}) {
  const [tab, setTab] = useState<Tab>(initialTab);
  const [providers, setProviders] = useState<Providers | null>(null);
  const [sections, setSections] = useState<ConfigSection[]>([]);
  const [note, setNote] = useState<string>("");
  const [error, setError] = useState<string>("");

  const load = useCallback(async () => {
    try {
      const [providerPayload, configPayload] = await Promise.all([
        api.get<Providers>("/api/providers"),
        api.get<{ sections: ConfigSection[] }>("/api/config"),
      ]);
      setProviders(providerPayload);
      setSections(configPayload.sections);
    } catch (failure) {
      setError(String(failure));
    }
  }, [api]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const say = (message: string) => {
    setNote(message);
    setError("");
    window.setTimeout(() => setNote(""), 4000);
  };

  return (
    <div className="modal-scrim" onClick={onClose}>
      <div className="modal settings" onClick={(event) => event.stopPropagation()}>
        <header className="modal-head">
          <h2>Settings</h2>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>

        <div className="settings-body">
          <nav className="settings-nav">
            <button
              className={tab === "model" ? "nav-item active" : "nav-item"}
              onClick={() => setTab("model")}
            >
              Model
            </button>
            <button
              className={tab === "providers" ? "nav-item active" : "nav-item"}
              onClick={() => setTab("providers")}
            >
              Providers
            </button>
            <div className="nav-divider" />
            {sections.map((section) => (
              <button
                key={section.name}
                className={tab === section.name ? "nav-item active" : "nav-item"}
                onClick={() => setTab(section.name)}
              >
                {section.title}
              </button>
            ))}
          </nav>

          <div className="settings-pane">
            {error && <div className="form-error">{error}</div>}
            {note && <div className="form-note">{note}</div>}

            {tab === "model" && providers && (
              <ModelPane
                api={api}
                providers={providers}
                onChanged={(payload) => {
                  setProviders(payload);
                  say("Saved.");
                }}
                onError={setError}
              />
            )}

            {tab === "providers" && providers && (
              <ProviderPane
                api={api}
                providers={providers}
                onChanged={(payload) => {
                  setProviders(payload);
                  say("Saved.");
                }}
                onError={setError}
              />
            )}

            {sections.map(
              (section) =>
                tab === section.name && (
                  <SectionForm
                    key={section.name}
                    api={api}
                    section={section}
                    onSaved={(updated, restart) => {
                      setSections((current) =>
                        current.map((entry) =>
                          entry.name === updated.name ? { ...entry, values: updated.values } : entry
                        )
                      );
                      say(restart ? "Saved — takes effect after a restart." : "Saved.");
                    }}
                    onError={setError}
                  />
                )
            )}
          </div>
        </div>

        <footer className="modal-foot">
          <span className="muted mono">{providers?.source || "using defaults — no config file yet"}</span>
          <button className="button" onClick={onClose}>
            Done
          </button>
        </footer>
      </div>
    </div>
  );
}

// --------------------------------------------------------------------------- //
// Model
// --------------------------------------------------------------------------- //
function ModelPane({
  api,
  providers,
  onChanged,
  onError,
}: {
  api: Api;
  providers: Providers;
  onChanged: (payload: Providers) => void;
  onError: (message: string) => void;
}) {
  const [busy, setBusy] = useState("");
  const [probe, setProbe] = useState<Record<string, string>>({});

  const act = async (body: Record<string, unknown>, key: string) => {
    setBusy(key);
    try {
      onChanged(await api.post<Providers>("/api/providers", body));
    } catch (failure) {
      onError(String(failure));
    } finally {
      setBusy("");
    }
  };

  const test = async (name: string) => {
    setBusy(`test:${name}`);
    setProbe((current) => ({ ...current, [name]: "…" }));
    try {
      const result = await api.post<{ ok: boolean; error?: string; latency_s?: number; model?: string }>(
        "/api/providers",
        { action: "test", name }
      );
      setProbe((current) => ({
        ...current,
        [name]: result.ok ? `reachable · ${result.latency_s}s` : result.error ?? "failed",
      }));
    } catch (failure) {
      setProbe((current) => ({ ...current, [name]: String(failure) }));
    } finally {
      setBusy("");
    }
  };

  return (
    <>
      <p className="pane-lede">
        The model the agent answers with. Everything configured is selectable; the one in bold is
        live.
      </p>

      <ul className="model-list">
        {providers.providers.map((provider) => (
          <li key={provider.name} className={provider.active ? "model-row active" : "model-row"}>
            <button
              className="model-select"
              onClick={() => void act({ action: "select", name: provider.name }, provider.name)}
              disabled={provider.active || busy !== ""}
              title={provider.active ? "Already selected" : `Use ${provider.name}`}
            >
              <span className="radio">{provider.active ? "●" : "○"}</span>
              <span className="model-name mono">{provider.model}</span>
              <span className="model-provider">{provider.name}</span>
              <span className="tag">{provider.type}</span>
              {!provider.has_key && <span className="tag warn">no key</span>}
              {provider.roles.map((role) => (
                <span key={role} className="tag role">
                  {role}
                </span>
              ))}
            </button>

            <ModelField
              value={provider.model}
              options={provider.models}
              onCommit={(model) =>
                model !== provider.model &&
                void act({ action: "model", name: provider.name, model }, provider.name)
              }
            />

            <button
              className="button subtle"
              onClick={() => void test(provider.name)}
              disabled={busy !== ""}
            >
              Test
            </button>
            {probe[provider.name] && <span className="probe">{probe[provider.name]}</span>}
          </li>
        ))}
      </ul>

      <h3>Roles</h3>
      <p className="pane-lede">
        Different parts of the agent can use different models — a cheap one to summarise, a strong
        one to plan. Unset roles use the selected model.
      </p>
      <div className="role-grid">
        {Object.entries(providers.roles).map(([role, target]) => (
          <label key={role} className="field inline">
            <span className="field-label">{role}</span>
            <select
              value={providers.providers.some((p) => p.name === target) && target !== providers.default ? target : ""}
              onChange={(event) =>
                void act({ action: "roles", roles: { [role]: event.target.value } }, role)
              }
            >
              <option value="">default ({providers.default})</option>
              {providers.providers.map((provider) => (
                <option key={provider.name} value={provider.name}>
                  {provider.name} · {provider.model}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>

      <h3>Fallbacks</h3>
      <p className="pane-lede">Tried in order when the selected provider fails.</p>
      <div className="chip-row">
        {providers.providers
          .filter((provider) => !provider.active)
          .map((provider) => {
            const on = providers.fallbacks.includes(provider.name);
            return (
              <button
                key={provider.name}
                className={on ? "chip on" : "chip"}
                onClick={() =>
                  void act(
                    {
                      action: "fallbacks",
                      fallbacks: on
                        ? providers.fallbacks.filter((name) => name !== provider.name)
                        : [...providers.fallbacks, provider.name],
                    },
                    provider.name
                  )
                }
              >
                {provider.name}
              </button>
            );
          })}
        {providers.providers.length < 2 && (
          <span className="muted">Add a second provider to have something to fall back to.</span>
        )}
      </div>
    </>
  );
}

/** A model name: free text, with the known ones one click away. */
function ModelField({
  value,
  options,
  onCommit,
}: {
  value: string;
  options: string[];
  onCommit: (value: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const listId = useMemo(() => `models-${Math.random().toString(36).slice(2)}`, []);

  return (
    <>
      <input
        className="model-input mono"
        value={draft}
        list={listId}
        spellCheck={false}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => onCommit(draft.trim())}
        onKeyDown={(event) => {
          if (event.key === "Enter") (event.target as HTMLInputElement).blur();
          if (event.key === "Escape") setDraft(value);
        }}
      />
      <datalist id={listId}>
        {options.map((option) => (
          <option key={option} value={option} />
        ))}
      </datalist>
    </>
  );
}

// --------------------------------------------------------------------------- //
// Providers
// --------------------------------------------------------------------------- //
const BLANK = {
  name: "",
  type: "openai",
  model: "",
  api_key: "",
  base_url: "",
  temperature: 0.2,
};

function ProviderPane({
  api,
  providers,
  onChanged,
  onError,
}: {
  api: Api;
  providers: Providers;
  onChanged: (payload: Providers) => void;
  onError: (message: string) => void;
}) {
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState({ ...BLANK });
  const [busy, setBusy] = useState(false);

  const types = new Map(providers.types.map((entry) => [entry.type, entry]));
  const chosen: ProviderType | undefined = types.get(draft.type);

  const startNew = () => {
    const first = providers.types[0];
    setEditing("");
    setDraft({ ...BLANK, type: first?.type ?? "openai", model: first?.models[0] ?? "" });
  };

  const startEdit = (provider: ProviderRow) => {
    setEditing(provider.name);
    setDraft({
      name: provider.name,
      type: provider.type,
      model: provider.model,
      api_key: "",
      base_url: provider.base_url,
      temperature: provider.temperature,
    });
  };

  const save = async () => {
    setBusy(true);
    try {
      const values: Record<string, unknown> = {
        type: draft.type,
        model: draft.model,
        base_url: draft.base_url || null,
        temperature: draft.temperature,
      };
      // An untouched key field means "keep what is stored"; sending the empty
      // string would clear a working credential on every save.
      if (draft.api_key) values.api_key = draft.api_key;
      onChanged(
        await api.post<Providers>("/api/providers", {
          action: "save",
          name: draft.name,
          values,
        })
      );
      setEditing(null);
    } catch (failure) {
      onError(String(failure));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (name: string) => {
    try {
      onChanged(await api.post<Providers>("/api/providers", { action: "remove", name }));
    } catch (failure) {
      onError(String(failure));
    }
  };

  return (
    <>
      <div className="pane-head">
        <p className="pane-lede">
          A provider is an endpoint plus a credential. Local backends need neither a key nor a
          reachable internet connection.
        </p>
        <button className="button primary" onClick={startNew}>
          Add provider
        </button>
      </div>

      <ul className="provider-list">
        {providers.providers.map((provider) => (
          <li key={provider.name} className="provider-row">
            <div className="provider-main">
              <span className="provider-name">{provider.name}</span>
              <span className="tag">{provider.type}</span>
              {provider.active && <span className="tag on">selected</span>}
            </div>
            <div className="provider-detail mono">
              {provider.model} · {provider.base_url || "default endpoint"} ·{" "}
              {provider.has_key ? `key ${provider.key_hint}` : "no key"}
            </div>
            <div className="provider-actions">
              <button className="button subtle" onClick={() => startEdit(provider)}>
                Edit
              </button>
              <button
                className="button subtle danger"
                onClick={() => void remove(provider.name)}
                disabled={providers.providers.length < 2}
                title={
                  providers.providers.length < 2
                    ? "The only provider cannot be removed"
                    : `Remove ${provider.name}`
                }
              >
                Remove
              </button>
            </div>
          </li>
        ))}
      </ul>

      {editing !== null && (
        <div className="provider-editor">
          <h3>{editing ? `Edit ${editing}` : "New provider"}</h3>

          <label className="field">
            <span className="field-label">Name</span>
            <input
              value={draft.name}
              disabled={Boolean(editing)}
              spellCheck={false}
              placeholder="work-openai"
              onChange={(event) => setDraft({ ...draft, name: event.target.value })}
            />
            <span className="field-help">What you will call it. Not sent anywhere.</span>
          </label>

          <label className="field">
            <span className="field-label">Type</span>
            <select
              value={draft.type}
              onChange={(event) => {
                const next = types.get(event.target.value);
                setDraft({
                  ...draft,
                  type: event.target.value,
                  base_url: next?.default_base_url ?? "",
                  model: next?.models[0] ?? draft.model,
                });
              }}
            >
              {providers.types.map((entry) => (
                <option key={entry.type} value={entry.type}>
                  {entry.type}
                  {entry.local ? " (local)" : ""}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span className="field-label">Model</span>
            <input
              className="mono"
              value={draft.model}
              spellCheck={false}
              list="provider-models"
              onChange={(event) => setDraft({ ...draft, model: event.target.value })}
            />
            <datalist id="provider-models">
              {(chosen?.models ?? []).map((model) => (
                <option key={model} value={model} />
              ))}
            </datalist>
          </label>

          <label className="field">
            <span className="field-label">Endpoint</span>
            <input
              className="mono"
              value={draft.base_url}
              spellCheck={false}
              placeholder={chosen?.default_base_url ?? ""}
              onChange={(event) => setDraft({ ...draft, base_url: event.target.value })}
            />
          </label>

          <label className="field">
            <span className="field-label">
              API key {chosen?.requires_key ? "" : "(optional)"}
            </span>
            <input
              type="password"
              className="mono"
              value={draft.api_key}
              spellCheck={false}
              autoComplete="off"
              placeholder={editing ? "leave blank to keep the stored key" : ""}
              onChange={(event) => setDraft({ ...draft, api_key: event.target.value })}
            />
            <span className="field-help">
              Written to your config file and never shown again.
            </span>
          </label>

          <div className="editor-actions">
            <button className="button" onClick={() => setEditing(null)}>
              Cancel
            </button>
            <button
              className="button primary"
              onClick={() => void save()}
              disabled={busy || !draft.name.trim() || !draft.model.trim()}
            >
              {busy ? "Saving…" : "Save provider"}
            </button>
          </div>
        </div>
      )}
    </>
  );
}

// --------------------------------------------------------------------------- //
// Generated section forms
// --------------------------------------------------------------------------- //
function SectionForm({
  api,
  section,
  onSaved,
  onError,
}: {
  api: Api;
  section: ConfigSection;
  onSaved: (section: ConfigSection, restartRequired: boolean) => void;
  onError: (message: string) => void;
}) {
  const [values, setValues] = useState<Record<string, unknown>>(section.values);
  const [busy, setBusy] = useState(false);
  useEffect(() => setValues(section.values), [section]);

  const dirty = JSON.stringify(values) !== JSON.stringify(section.values);
  const fields = Object.entries(section.schema.properties ?? {});

  const save = async () => {
    setBusy(true);
    try {
      const result = await api.post<{
        section: string;
        values: Record<string, unknown>;
        restart_required: boolean;
      }>("/api/config", { section: section.name, values, persist: true });
      onSaved({ ...section, values: result.values }, result.restart_required);
    } catch (failure) {
      onError(String(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <p className="pane-lede">{section.description}</p>

      <div className="form">
        {fields.map(([key, field]) => (
          <Field
            key={key}
            name={key}
            schema={resolve(field, section.schema)}
            root={section.schema}
            value={values[key]}
            onChange={(next) => setValues({ ...values, [key]: next })}
          />
        ))}
      </div>

      <div className="editor-actions sticky">
        <button className="button" onClick={() => setValues(section.values)} disabled={!dirty}>
          Revert
        </button>
        <button className="button primary" onClick={() => void save()} disabled={!dirty || busy}>
          {busy ? "Saving…" : "Save"}
        </button>
      </div>
    </>
  );
}

/** Follow `$ref` and unwrap the `anyOf: [T, null]` Pydantic emits for optionals. */
function resolve(schema: FieldSchema, root: FieldSchema): FieldSchema {
  let current = schema;
  if (current.$ref) {
    const name = current.$ref.split("/").pop() ?? "";
    current = { ...(root.$defs?.[name] ?? {}), ...current, $ref: undefined };
  }
  if (current.allOf?.length === 1) {
    current = { ...resolve(current.allOf[0], root), ...current, allOf: undefined };
  }
  if (current.anyOf) {
    const real = current.anyOf.find((entry) => entry.type !== "null" || entry.$ref);
    if (real) {
      current = { ...resolve(real, root), title: current.title, description: current.description };
    }
  }
  return current;
}

function typeOf(schema: FieldSchema): string {
  if (schema.enum) return "enum";
  const declared = Array.isArray(schema.type)
    ? schema.type.find((entry) => entry !== "null")
    : schema.type;
  return declared ?? (schema.properties ? "object" : "string");
}

function label(name: string, schema: FieldSchema): string {
  return schema.title ?? name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

function Field({
  name,
  schema,
  root,
  value,
  onChange,
  depth = 0,
}: {
  name: string;
  schema: FieldSchema;
  root: FieldSchema;
  value: unknown;
  onChange: (value: unknown) => void;
  depth?: number;
}) {
  const kind = typeOf(schema);

  if (kind === "object" && schema.properties) {
    // Nested sections — planner, embeddings, stt — render as a titled group
    // rather than a JSON blob. One level of nesting is all the schema has.
    const nested = (value ?? {}) as Record<string, unknown>;
    return (
      <fieldset className="field-group" style={{ marginLeft: depth * 8 }}>
        <legend>{label(name, schema)}</legend>
        {Object.entries(schema.properties).map(([key, child]) => (
          <Field
            key={key}
            name={key}
            schema={resolve(child, root)}
            root={root}
            value={nested[key]}
            depth={depth + 1}
            onChange={(next) => onChange({ ...nested, [key]: next })}
          />
        ))}
      </fieldset>
    );
  }

  if (kind === "boolean") {
    return (
      <label className="field toggle">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span className="field-label">{label(name, schema)}</span>
        {schema.description && <span className="field-help">{schema.description}</span>}
      </label>
    );
  }

  if (kind === "enum") {
    return (
      <label className="field">
        <span className="field-label">{label(name, schema)}</span>
        <select value={String(value ?? "")} onChange={(event) => onChange(event.target.value)}>
          {(schema.enum ?? []).map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </select>
        {schema.description && <span className="field-help">{schema.description}</span>}
      </label>
    );
  }

  if (kind === "integer" || kind === "number") {
    return (
      <label className="field">
        <span className="field-label">{label(name, schema)}</span>
        <input
          type="number"
          value={value === null || value === undefined ? "" : String(value)}
          min={schema.minimum}
          max={schema.maximum}
          step={kind === "integer" ? 1 : "any"}
          onChange={(event) => {
            const raw = event.target.value;
            if (raw === "") return onChange(null);
            onChange(kind === "integer" ? parseInt(raw, 10) : parseFloat(raw));
          }}
        />
        {schema.description && <span className="field-help">{schema.description}</span>}
      </label>
    );
  }

  if (kind === "array") {
    // Lists in this schema are lists of short strings — permissions, globs,
    // paths. One per line beats a tag widget nobody can paste into.
    const list = Array.isArray(value) ? (value as unknown[]).map(String) : [];
    return (
      <label className="field">
        <span className="field-label">{label(name, schema)}</span>
        <textarea
          className="mono"
          rows={Math.min(Math.max(list.length + 1, 2), 10)}
          value={list.join("\n")}
          spellCheck={false}
          onChange={(event) =>
            onChange(
              event.target.value
                .split("\n")
                .map((line) => line.trim())
                .filter(Boolean)
            )
          }
        />
        {schema.description && <span className="field-help">{schema.description}</span>}
      </label>
    );
  }

  const text = value === null || value === undefined ? "" : String(value);
  const long = text.length > 80;
  return (
    <label className="field">
      <span className="field-label">{label(name, schema)}</span>
      {long ? (
        <textarea
          rows={3}
          value={text}
          onChange={(event) => onChange(event.target.value || null)}
        />
      ) : (
        <input
          value={text}
          spellCheck={false}
          onChange={(event) => onChange(event.target.value || null)}
        />
      )}
      {schema.description && <span className="field-help">{schema.description}</span>}
    </label>
  );
}
