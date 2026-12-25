# Skill: Create App

## When to Use

- You chose the **Python** flavour (see the flavour table in `AGENTS.md`)
- User asks how to structure a Python app
- User wants to publish a Python app to Hugging Face

JS apps are the default and are covered by `skills/create-js-app.md`. Python apps can still bundle a web UI in `static/`.

## Quick Check

If an app folder already exists with `README.md` containing `reachy_mini_python_app` tag, the app structure is probably already set up. In doubt, double check.

---

## Procedure

### Step 1: Use the App Assistant

**CRITICAL: Never create app folders manually.** Always use the assistant - it handles boilerplate, metadata tags, entry points, and proper structure. Manual creation leads to subtle issues that are hard to debug.

**IMPORTANT: Create the app locally, and ask the user before publishing it.** `--publish` creates a Space under their name, **public** unless you add `--private`. Step 3 says when to publish.

**If the command fails for any reason:** Ask the user to run it manually in their terminal rather than attempting complex workarounds.

```bash
# Default template - minimal blank app (recommended for most cases):
reachy-mini-app-assistant create <app_name> <path>

# Conversation template - fork of the conversation app:
reachy-mini-app-assistant create --template conversation <app_name> <path>
```

#### Which template to choose?

| Template | Use when |
|----------|----------|
| **default** | Most apps. Gives you a minimal working structure to build from scratch. |
| **conversation** | App needs LLM integration, speech, or making the robot talk. Forks the conversation app with a locked profile - includes audio pipeline, LLM tools, and all the plumbing already set up. |

**IMPORTANT: Both `app_name` AND `path` are required for non-interactive mode.** If either is omitted, the command will prompt interactively (which fails in non-TTY environments like Claude Code).

Options:
- `--template conversation` - Fork the conversation app (for LLM/speech apps)
- `--publish` - Also publish the app as a Hugging Face Space right away (ask the user first)
- `--private` - Make the HF Space private (default is public)

Example:
```bash
reachy-mini-app-assistant create my_app_name .
reachy-mini-app-assistant create --template conversation my_assistant .
```

### Step 2: Understand the Generated Structure

```
my_app/
├── index.html              # HuggingFace Space landing page
├── style.css               # Landing page styles
├── pyproject.toml          # Package config (includes reachy_mini tag!)
├── README.md               # Must contain reachy_mini tag in YAML frontmatter
├── .gitignore
└── my_app/
    ├── __init__.py
    ├── main.py             # Your app code (run method)
    └── static/             # Optional web UI
        ├── index.html
        ├── style.css
        └── main.js
```

### Step 3: Development Workflow

1. **Create locally** and check that the app starts
2. **Offer to publish it as a private Space**, to get an online copy and a Git history. The user must first log in to Hugging Face, for its tools and for Git: see "Publishing to Hugging Face" in `docs/source/SDK/apps.md`. Let them type the token themselves
   ```bash
   reachy-mini-app-assistant publish /path/to/app --private
   ```
3. **Develop iteratively**: `git add`, `git commit`, `git push`
4. **Validate** with `reachy-mini-app-assistant check /path/to/app`
5. **Make the Space public** only when the user asks. From then on, push only versions that work: users install the latest version pushed. To keep unfinished work apart, the same page explains how to develop on GitHub

### Step 4: Before Writing Code

Create a `plan.md` file in the app directory with:
- Your understanding of what the user wants
- Technical approach (components, patterns)
- Questions that need clarification

Wait for user to answer questions before implementing.

---

## Full Tutorial

For detailed guide with screenshots: https://huggingface.co/blog/pollen-robotics/make-and-publish-your-reachy-mini-apps

---

## Common Patterns to Consider

When planning the app, consider which patterns apply:

| Pattern | When to use | Reference app |
|---------|-------------|---------------|
| Web UI | User needs visual interface | Most apps have optional static/ folder |
| No-GUI (antenna trigger) | Simple apps, kiosk mode | `reachy_mini_simon` |
| Control loop | Real-time reactivity needed | `reachy_mini_conversation_app/moves.py` |
| Head as controller | Games, recording | `fire_nation_attacked`, `marionette` |
| LLM integration | AI-powered behavior | `reachy_mini_conversation_app` |

---

## Creating a Beautiful Landing Page (index.html)

The root `index.html` is the landing page shown on Hugging Face Spaces. A well-designed landing page makes your app look professional and helps users understand what it does.

**Reference template:** Use the [Marionette app](https://huggingface.co/spaces/RemiFabre/marionette) as a template for the structure and styling.

### Structure

A good landing page has three sections:

1. **Hero Section** - Video/image + title + description
2. **Technical Section** - "How it works" steps + features
3. **Footer** - Resources, links, social media

### Key Elements

```
index.html
├── Hero Section
│   ├── Demo video (autoplay, loop, muted)
│   ├── App emoji + title
│   ├── Tags (categories)
│   └── Short description (1-2 sentences)
│
├── Technical Section
│   ├── "How it works" (numbered steps)
│   └── "Features" or additional info
│
└── Footer
    ├── Resources (docs, troubleshooting)
    ├── Reachy Mini Apps links
    └── Social media icons
```

### Assets

Put demo videos/images in `<app_name>/assets/`:

```
my_app/
├── index.html              # References my_app/assets/demo.mp4
├── my_app/
│   ├── assets/
│   │   └── demo.mp4        # Demo video
│   ├── main.py
│   └── static/             # Web UI (if any)
```

Video tag example:
```html
<video autoplay loop muted playsinline>
  <source src="my_app/assets/demo.mp4" type="video/mp4" />
</video>
```

### Styling

Use the Marionette CSS as a starting point:
- Inter font from Google Fonts
- CSS variables for colors (`--primary: #FF9900` for Pollen orange)
- Responsive grid layout (`grid-template-columns: 1fr 1fr` on desktop)
- Numbered steps with orange circles
- Footer with social media SVG icons

### Quick Checklist

- [ ] Hero with video/image showing the app in action
- [ ] Clear title and short tagline
- [ ] Tags describing the app's purpose
- [ ] "How it works" numbered steps (4 steps max)
- [ ] Footer with standard Pollen/Reachy links
- [ ] Responsive design (works on mobile)
- [ ] All CSS inline in `<style>` tag (no external stylesheet needed)
