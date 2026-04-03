import { NavLink } from "react-router-dom";

const links = [
  { to: "/", label: "Query", icon: "🔍" },
  { to: "/map", label: "Mind Map", icon: "🧠" },
  { to: "/ingest", label: "Ingest", icon: "📥" },
  { to: "/documents", label: "Documents", icon: "📚" },
];

export default function Sidebar() {
  return (
    <aside className="w-16 lg:w-48 flex-shrink-0 bg-gray-900 border-r border-gray-800 flex flex-col py-4">
      <div className="px-4 mb-6 hidden lg:block">
        <h1 className="text-lg font-bold text-white">HuRag</h1>
        <p className="text-xs text-gray-500 mt-0.5">Human-inspired RAG</p>
      </div>
      <div className="px-2 lg:px-3 hidden lg:block text-[10px] uppercase tracking-widest text-gray-600 mb-2 font-semibold">
        Navigation
      </div>
      <nav className="space-y-1 px-2">
        {links.map((l) => (
          <NavLink
            key={l.to}
            to={l.to}
            end={l.to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-3 px-2 lg:px-3 py-2 rounded-lg text-sm transition-colors ${
                isActive
                  ? "bg-indigo-600 text-white"
                  : "text-gray-400 hover:text-white hover:bg-gray-800"
              }`
            }
          >
            <span className="text-base">{l.icon}</span>
            <span className="hidden lg:inline font-medium">{l.label}</span>
          </NavLink>
        ))}
      </nav>
    </aside>
  );
}
