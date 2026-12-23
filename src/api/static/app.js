(() => {
  "use strict";

  const ALLERGENS_STORAGE_KEY = "chefai_selected_allergens";
  const GOAL_STORAGE_KEY = "chefai_daily_kcal_goal";
  const LOG_STORAGE_PREFIX = "chefai_meal_log_";
  const MAX_FILE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

  // Republic of Türkiye Ministry of Health (TÜBER) adult daily reference values
  const DAILY_REF = {
    calories_kcal: 2000,
    protein_g: 50,
    carbs_g: 260,
    fat_g: 65,
    fiber_g: 25,
  };

  const ALLERGEN_OPTIONS = [
    { key: "gluten", label: "Gluten", icon: "🌾" },
    { key: "sut", label: "Dairy", icon: "🥛" },
    { key: "yumurta", label: "Egg", icon: "🥚" },
    { key: "et", label: "Red Meat", icon: "🥩" },
    { key: "tavuk", label: "Chicken", icon: "🍗" },
    { key: "avokado", label: "Avocado", icon: "🥑" },
    { key: "nohut", label: "Chickpea", icon: "🫘" },
    { key: "balik", label: "Fish & Seafood", icon: "🐟" },
    { key: "findik", label: "Tree Nuts", icon: "🌰" },
  ];

  const ALLERGEN_LABEL_MAP = Object.fromEntries(
    ALLERGEN_OPTIONS.map((item) => [item.key, item.label])
  );

  // App State
  let selectedFile = null;
  let previewObjectUrl = null;
  let isAnalyzing = false;
  let selectedAllergens = loadSavedAllergens();
  let libraryExcludedAllergens = new Set();
  let allDishes = [];
  const dishDisplayMap = {};

  let currentResult = null; // { predData, allergyData, elapsedMs }
  let currentMultiplier = 1;
  let toastTimer = null;

  // Helpers
  function todayKey() {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }

  function formatDishName(raw, explicit) {
    if (explicit) return explicit;
    if (dishDisplayMap[raw]) return dishDisplayMap[raw];
    return String(raw || "")
      .split("_")
      .filter(Boolean)
      .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
      .join(" ");
  }

  function formatModelShort(name) {
    if (!name) return "Model";
    if (name.includes("efficientnetv2_b0")) return "EfficientNetV2-B0";
    if (name.includes("resnet50")) return "ResNet-50";
    return name;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function shortSourceTag(src) {
    if (!src) return "";
    if (src.includes("TürKomp")) return "TürKomp";
    if (src.includes("TÜBER")) return "MoH TÜBER";
    if (src.includes("USDA")) return "USDA";
    return src;
  }

  function loadSavedAllergens() {
    try {
      const raw = window.localStorage.getItem(ALLERGENS_STORAGE_KEY);
      if (!raw) return new Set();
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed)
        ? new Set(parsed.filter((k) => Object.hasOwn(ALLERGEN_LABEL_MAP, k)))
        : new Set();
    } catch {
      return new Set();
    }
  }

  function saveAllergens() {
    try {
      window.localStorage.setItem(ALLERGENS_STORAGE_KEY, JSON.stringify([...selectedAllergens]));
    } catch {
      // Ignore storage restrictions
    }
  }

  function loadDailyGoal() {
    try {
      const val = Number(window.localStorage.getItem(GOAL_STORAGE_KEY));
      return Number.isFinite(val) && val >= 800 && val <= 6000 ? Math.round(val) : DAILY_REF.calories_kcal;
    } catch {
      return DAILY_REF.calories_kcal;
    }
  }

  function saveDailyGoal(kcal) {
    try {
      window.localStorage.setItem(GOAL_STORAGE_KEY, String(Math.round(kcal)));
    } catch {
      // Ignore
    }
  }

  function loadTodayLog() {
    try {
      const raw = window.localStorage.getItem(LOG_STORAGE_PREFIX + todayKey());
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveTodayLog(entries) {
    try {
      window.localStorage.setItem(LOG_STORAGE_PREFIX + todayKey(), JSON.stringify(entries));
    } catch {
      // Ignore
    }
  }

  // DOM References
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const navKcalBadge = document.getElementById("nav-kcal-badge");
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabPanels = {
    analyze: document.getElementById("panel-analyze"),
    tracker: document.getElementById("panel-tracker"),
    library: document.getElementById("panel-library"),
  };

  // Analyze tab elements
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const dropPlaceholder = document.getElementById("drop-placeholder");
  const previewContainer = document.getElementById("preview-container");
  const previewImage = document.getElementById("preview-image");
  const fileNameEl = document.getElementById("file-name");
  const fileSizeEl = document.getElementById("file-size");
  const changeFileBtn = document.getElementById("change-file-btn");
  const clearFileBtn = document.getElementById("clear-file-btn");
  const uploadErrorEl = document.getElementById("upload-error");

  const allergenChipsEl = document.getElementById("allergen-chips");
  const clearAllergensBtn = document.getElementById("clear-allergens-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeSpinner = document.getElementById("analyze-spinner");
  const analyzeLabel = document.getElementById("analyze-label");

  const resultEmpty = document.getElementById("result-empty");
  const apiError = document.getElementById("api-error");
  const apiErrorMsg = document.getElementById("api-error-msg");
  const resultContent = document.getElementById("result-content");

  const unknownCard = document.getElementById("unknown-card");
  const unknownMessage = document.getElementById("unknown-message");
  const unknownConfBadge = document.getElementById("unknown-conf-badge");
  const unknownThreshBadge = document.getElementById("unknown-thresh-badge");
  const unknownLatencyBadge = document.getElementById("unknown-latency-badge");
  const unknownTop5List = document.getElementById("unknown-top5-list");
  const browseLibraryBtn = document.getElementById("browse-library-btn");

  const recognizedView = document.getElementById("recognized-view");
  const top1Name = document.getElementById("top1-name");
  const top1Confidence = document.getElementById("top1-confidence");
  const top1Bar = document.getElementById("top1-bar");
  const latencyBadge = document.getElementById("latency-badge");
  const rawClassBadge = document.getElementById("raw-class-badge");
  const verdictBanner = document.getElementById("verdict-banner");
  const verdictIcon = document.getElementById("verdict-icon");
  const verdictTitle = document.getElementById("verdict-title");
  const verdictBody = document.getElementById("verdict-body");
  const verdictList = document.getElementById("verdict-list");
  const verdictDisclaimer = document.getElementById("verdict-disclaimer");
  const top5List = document.getElementById("top5-list");

  const recipeCard = document.getElementById("recipe-card");
  const recipeTitle = document.getElementById("recipe-title");
  const recipeDesc = document.getElementById("recipe-desc");
  const recipePrep = document.getElementById("recipe-prep");
  const recipeCook = document.getElementById("recipe-cook");
  const recipeServings = document.getElementById("recipe-servings");
  const recipeIngredients = document.getElementById("recipe-ingredients");
  const recipeSteps = document.getElementById("recipe-steps");

  const nutritionCard = document.getElementById("nutrition-card");
  const nutrTotalKcal = document.getElementById("nutr-total-kcal");
  const nutrServingMeta = document.getElementById("nutr-serving-meta");
  const portionButtons = document.querySelectorAll(".portion-btn");
  const nutrProtein = document.getElementById("nutr-protein");
  const nutrCarbs = document.getElementById("nutr-carbs");
  const nutrFat = document.getElementById("nutr-fat");
  const nutrFiber = document.getElementById("nutr-fiber");
  const nutrDvPct = document.getElementById("nutr-dv-pct");
  const nutrTableBody = document.getElementById("nutr-table-body");
  const nutrTableTotal = document.getElementById("nutr-table-total");
  const logMealBtn = document.getElementById("log-meal-btn");

  // Tracker tab elements
  const trackerDateLabel = document.getElementById("tracker-date-label");
  const goalForm = document.getElementById("goal-form");
  const goalInput = document.getElementById("goal-input");
  const trackerConsumed = document.getElementById("tracker-consumed");
  const trackerGoal = document.getElementById("tracker-goal");
  const trackerRemainingLabel = document.getElementById("tracker-remaining-label");
  const trackerRemaining = document.getElementById("tracker-remaining");
  const trackerCalBar = document.getElementById("tracker-cal-bar");
  const macroProteinText = document.getElementById("macro-protein-text");
  const macroProteinBar = document.getElementById("macro-protein-bar");
  const macroCarbsText = document.getElementById("macro-carbs-text");
  const macroCarbsBar = document.getElementById("macro-carbs-bar");
  const macroFatText = document.getElementById("macro-fat-text");
  const macroFatBar = document.getElementById("macro-fat-bar");
  const macroFiberText = document.getElementById("macro-fiber-text");
  const macroFiberBar = document.getElementById("macro-fiber-bar");
  const mealLogEmpty = document.getElementById("meal-log-empty");
  const mealLogList = document.getElementById("meal-log-list");
  const clearLogBtn = document.getElementById("clear-log-btn");

  // Library tab & modal elements
  const librarySearch = document.getElementById("library-search");
  const libraryFilterChips = document.getElementById("library-filter-chips");
  const libraryGrid = document.getElementById("library-grid");
  const dishModal = document.getElementById("dish-modal");
  const modalDishTitle = document.getElementById("modal-dish-title");
  const modalBody = document.getElementById("modal-body");
  const modalCloseBtn = document.getElementById("modal-close-btn");
  const toastEl = document.getElementById("toast");

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2800);
  }

  function switchTab(tabName) {
    navTabs.forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    Object.entries(tabPanels).forEach(([key, panel]) => {
      const isCurrent = key === tabName;
      panel.classList.toggle("active", isCurrent);
      panel.hidden = !isCurrent;
    });
    if (tabName === "tracker") renderTracker();
  }

  // Health Check
  async function checkHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      statusPill.className = "status-pill status-ok";
      statusText.textContent = `Online · ${formatModelShort(data.model_name)} · ${data.num_classes || 30} Dishes`;
    } catch {
      statusPill.className = "status-pill status-error";
      statusText.textContent = "Service Offline";
    }
  }

  // Allergen Chips
  function renderAllergenChips() {
    allergenChipsEl.innerHTML = "";
    for (const item of ALLERGEN_OPTIONS) {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = selectedAllergens.has(item.key);
      btn.className = "chip" + (isSelected ? " selected" : "");
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.textContent = isSelected ? `✓ ${item.label}` : `${item.icon} ${item.label}`;
      btn.addEventListener("click", () => {
        if (selectedAllergens.has(item.key)) selectedAllergens.delete(item.key);
        else selectedAllergens.add(item.key);
        saveAllergens();
        renderAllergenChips();
      });
      allergenChipsEl.appendChild(btn);
    }
  }

  // File Selection
  function showUploadError(msg) {
    uploadErrorEl.textContent = msg;
    uploadErrorEl.classList.remove("hidden");
  }

  function clearUploadError() {
    uploadErrorEl.textContent = "";
    uploadErrorEl.classList.add("hidden");
  }

  function updateAnalyzeButton() {
    analyzeBtn.disabled = !selectedFile || isAnalyzing;
    analyzeSpinner.classList.toggle("hidden", !isAnalyzing);
    analyzeLabel.textContent = isAnalyzing ? "Analyzing..." : "Analyze Dish";
  }

  function setSelectedFile(file) {
    clearUploadError();
    if (!file) return;
    if (!ALLOWED_TYPES.has(file.type)) {
      showUploadError("Unsupported file type. Please upload a JPEG, PNG, or WebP image.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      showUploadError("File exceeds the 10 MB limit. Please choose a smaller image.");
      return;
    }
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    selectedFile = file;
    previewObjectUrl = URL.createObjectURL(file);
    previewImage.src = previewObjectUrl;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    dropPlaceholder.classList.add("hidden");
    previewContainer.classList.remove("hidden");
    dropZone.classList.add("has-file");
    updateAnalyzeButton();
  }

  function clearSelectedFile() {
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    selectedFile = null;
    fileInput.value = "";
    previewImage.removeAttribute("src");
    dropPlaceholder.classList.remove("hidden");
    previewContainer.classList.add("hidden");
    dropZone.classList.remove("has-file");
    clearUploadError();
    updateAnalyzeButton();
  }

  // Result Rendering
  function renderTop5(container, top5) {
    container.innerHTML = "";
    for (const entry of top5 || []) {
      const row = document.createElement("div");
      row.className = "top5-row";

      const head = document.createElement("div");
      head.className = "top5-head";
      const name = document.createElement("span");
      name.textContent = formatDishName(entry.class_name);
      const pct = document.createElement("span");
      pct.className = "top5-pct";
      pct.textContent = `${(entry.confidence * 100).toFixed(1)}%`;
      head.append(name, pct);

      const track = document.createElement("div");
      track.className = "top5-track";
      const fill = document.createElement("div");
      fill.className = "top5-fill";
      fill.style.width = `${Math.min(100, Math.max(1, entry.confidence * 100))}%`;
      track.appendChild(fill);

      row.append(head, track);
      container.appendChild(row);
    }
  }

  function renderVerdict(predData, allergyData, chosenKeys) {
    verdictList.innerHTML = "";
    verdictList.classList.add("hidden");
    verdictDisclaimer.classList.add("hidden");

    const dishLabel = formatDishName(predData.class_name, predData.display_name);

    if (!chosenKeys.length || !allergyData) {
      verdictBanner.className = "verdict-banner verdict-info";
      verdictIcon.textContent = "i";
      verdictTitle.textContent = "No Personal Allergens Selected";
      const inherent = predData.dish_allergens || [];
      if (inherent.length) {
        const names = inherent.map((k) => ALLERGEN_LABEL_MAP[k] || k).join(", ");
        verdictBody.textContent = `${dishLabel} typically contains: ${names}. Select your allergens on the left for a personalized safety check.`;
      } else {
        verdictBody.textContent = `${dishLabel} is free of all 9 tracked allergens. Select allergens on the left anytime to check other dishes.`;
      }
      return;
    }

    if (allergyData.safe === false) {
      verdictBanner.className = "verdict-banner verdict-danger";
      verdictIcon.textContent = "!";
      verdictTitle.textContent = "Allergen Risk Detected";
      verdictBody.textContent = `${dishLabel} may contain the following selected allergens:`;
      const matched = chosenKeys.filter((k) =>
        (predData.dish_allergens || []).includes(k)
      );
      const items = matched.length ? matched : allergyData.warnings || [];
      for (const item of items) {
        const li = document.createElement("li");
        li.textContent = ALLERGEN_LABEL_MAP[item] || item;
        verdictList.appendChild(li);
      }
      verdictList.classList.remove("hidden");
      verdictDisclaimer.classList.remove("hidden");
      return;
    }

    verdictBanner.className = "verdict-banner verdict-safe";
    verdictIcon.textContent = "✓";
    verdictTitle.textContent = "No Selected Allergens Detected";
    const checkedLabels = chosenKeys.map((k) => ALLERGEN_LABEL_MAP[k] || k).join(", ");
    verdictBody.textContent = `Checked against: ${checkedLabels}.`;
    verdictDisclaimer.classList.remove("hidden");
  }

  function renderRecipe(recipe) {
    if (!recipe) {
      recipeCard.classList.add("hidden");
      return;
    }
    recipeTitle.textContent = recipe.display_name;
    recipeDesc.textContent = recipe.description || "";
    recipePrep.textContent = `Prep: ${recipe.prep_time_min} min`;
    recipeCook.textContent = `Cook: ${recipe.cook_time_min} min`;
    recipeServings.textContent = `Yield: ${recipe.servings}`;

    recipeIngredients.innerHTML = "";
    for (const ing of recipe.ingredients || []) {
      const li = document.createElement("li");
      li.className = "checklist-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.addEventListener("change", () => li.classList.toggle("checked", cb.checked));
      const span = document.createElement("span");
      span.textContent = ing;
      li.append(cb, span);
      recipeIngredients.appendChild(li);
    }

    recipeSteps.innerHTML = "";
    for (const step of recipe.steps || []) {
      const li = document.createElement("li");
      li.textContent = step;
      recipeSteps.appendChild(li);
    }

    recipeCard.classList.remove("hidden");
  }

  function buildNutritionTableRows(tbody, nutrition, mult) {
    tbody.innerHTML = "";
    let sumKcal = 0;
    for (const row of nutrition.ingredients_breakdown || []) {
      const scaledG = Math.round(row.amount_g * mult * 10) / 10;
      const scaledKcal = Math.round(row.calories_kcal * mult * 10) / 10;
      sumKcal += scaledKcal;

      const tr = document.createElement("tr");

      const tdName = document.createElement("td");
      const nameSpan = document.createElement("span");
      nameSpan.className = "ing-name";
      nameSpan.textContent = row.name;
      const measureSpan = document.createElement("span");
      measureSpan.className = "ing-measure";
      measureSpan.textContent = mult === 1 ? row.household_measure : `${row.household_measure} × ${mult}`;
      tdName.append(nameSpan, measureSpan);

      const tdWeight = document.createElement("td");
      tdWeight.className = "num";
      tdWeight.textContent = `${scaledG} g`;

      const tdRef = document.createElement("td");
      tdRef.className = "num";
      tdRef.innerHTML = `${Math.round(row.kcal_per_100g)} kcal<span class="ref-src">${shortSourceTag(row.reference_source)}</span>`;

      const tdKcal = document.createElement("td");
      tdKcal.className = "num";
      const barWrap = document.createElement("div");
      barWrap.className = "kcal-bar-cell";
      const kcalTxt = document.createElement("span");
      kcalTxt.textContent = `${scaledKcal.toFixed(1)} kcal (${row.calorie_share_pct.toFixed(0)}%)`;
      const shareTrack = document.createElement("div");
      shareTrack.className = "mini-share-track";
      const shareFill = document.createElement("div");
      shareFill.className = "mini-share-fill";
      shareFill.style.width = `${Math.min(100, Math.max(0, row.calorie_share_pct))}%`;
      shareTrack.appendChild(shareFill);
      barWrap.append(kcalTxt, shareTrack);
      tdKcal.appendChild(barWrap);

      tr.append(tdName, tdWeight, tdRef, tdKcal);
      tbody.appendChild(tr);
    }
    return Math.round(sumKcal);
  }

  function renderNutrition(nutrition, mult) {
    if (!nutrition) {
      nutritionCard.classList.add("hidden");
      return;
    }
    const scaledGrams = Math.round(nutrition.serving_size_g * mult);
    const totalKcal = buildNutritionTableRows(nutrTableBody, nutrition, mult);
    const protein = (nutrition.protein_g * mult).toFixed(1);
    const carbs = (nutrition.carbs_g * mult).toFixed(1);
    const fat = (nutrition.fat_g * mult).toFixed(1);
    const fiber = (nutrition.fiber_g * mult).toFixed(1);
    const dvPct = Math.round((totalKcal / DAILY_REF.calories_kcal) * 100);

    nutrTotalKcal.textContent = String(totalKcal);
    nutrServingMeta.textContent = `(${scaledGrams} g · ${mult}× serving)`;
    nutrProtein.textContent = `${protein} g`;
    nutrCarbs.textContent = `${carbs} g`;
    nutrFat.textContent = `${fat} g`;
    nutrFiber.textContent = `${fiber} g`;
    nutrDvPct.textContent = `${dvPct}%`;
    nutrTableTotal.textContent = `${totalKcal} kcal`;

    nutritionCard.classList.remove("hidden");
  }

  function renderUnknown(predData, elapsedMs) {
    recognizedView.classList.add("hidden");
    recipeCard.classList.add("hidden");
    nutritionCard.classList.add("hidden");
    unknownCard.classList.remove("hidden");

    unknownMessage.textContent =
      predData.message ||
      "Dish not found in our 30-dish library. Please upload a clear photo of one of the supported dishes.";
    unknownConfBadge.textContent = `Top confidence: ${(predData.confidence * 100).toFixed(1)}%`;
    const thresh = predData.confidence_threshold != null ? predData.confidence_threshold : 0.5;
    unknownThreshBadge.textContent = `Threshold: ${(thresh * 100).toFixed(0)}%`;
    unknownLatencyBadge.textContent = `Latency: ${Math.round(elapsedMs)} ms`;
    renderTop5(unknownTop5List, predData.top5);
  }

  function renderRecognized(predData, allergyData, chosenKeys, elapsedMs) {
    unknownCard.classList.add("hidden");
    recognizedView.classList.remove("hidden");

    const pct = (predData.confidence * 100).toFixed(1);
    top1Name.textContent = formatDishName(predData.class_name, predData.display_name);
    top1Confidence.textContent = `${pct}%`;
    top1Bar.style.width = `${Math.min(100, Math.max(2, predData.confidence * 100))}%`;
    latencyBadge.textContent = `Latency: ${Math.round(elapsedMs)} ms`;
    rawClassBadge.textContent = predData.class_name;

    renderVerdict(predData, allergyData, chosenKeys);
    renderTop5(top5List, predData.top5);
    renderRecipe(predData.recipe || (allergyData && allergyData.recipe) || null);

    currentMultiplier = 1;
    portionButtons.forEach((b) => b.classList.toggle("active", Number(b.dataset.mult) === 1));
    renderNutrition(predData.nutrition || (allergyData && allergyData.nutrition) || null, 1);
  }

  async function runAnalysis() {
    if (!selectedFile || isAnalyzing) return;
    isAnalyzing = true;
    updateAnalyzeButton();
    apiError.classList.add("hidden");

    const chosenKeys = [...selectedAllergens];
    const start = performance.now();

    try {
      const makeForm = () => {
        const fd = new FormData();
        fd.append("file", selectedFile);
        return fd;
      };

      const predictReq = fetch("/predict", { method: "POST", body: makeForm() });
      const allergyReq = chosenKeys.length
        ? fetch(`/check-allergy?allergens=${encodeURIComponent(chosenKeys.join(","))}`, {
            method: "POST",
            body: makeForm(),
          })
        : Promise.resolve(null);

      const [predRes, allergyRes] = await Promise.all([predictReq, allergyReq]);
      const elapsedMs = performance.now() - start;

      if (!predRes.ok) {
        const detail = await predRes.json().catch(() => ({}));
        throw new Error(detail.detail || `Prediction request failed (HTTP ${predRes.status}).`);
      }
      const predData = await predRes.json();

      let allergyData = null;
      if (allergyRes) {
        if (!allergyRes.ok) {
          const detail = await allergyRes.json().catch(() => ({}));
          throw new Error(detail.detail || `Allergy check failed (HTTP ${allergyRes.status}).`);
        }
        allergyData = await allergyRes.json();
      }

      currentResult = { predData, allergyData, elapsedMs };
      resultEmpty.classList.add("hidden");
      resultContent.classList.remove("hidden");

      if (predData.recognized === false) {
        renderUnknown(predData, elapsedMs);
      } else {
        renderRecognized(predData, allergyData, chosenKeys, elapsedMs);
      }
    } catch (err) {
      resultEmpty.classList.add("hidden");
      resultContent.classList.add("hidden");
      apiErrorMsg.textContent = err instanceof Error ? err.message : "Unexpected error occurred.";
      apiError.classList.remove("hidden");
    } finally {
      isAnalyzing = false;
      updateAnalyzeButton();
    }
  }

  // Daily Calorie Tracker Logic
  function logMeal(dishName, className, nutrition, mult) {
    const entries = loadTodayLog();
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const entry = {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      class_name: className,
      display_name: dishName,
      multiplier: mult,
      grams: Math.round(nutrition.serving_size_g * mult),
      calories_kcal: Math.round(nutrition.calories_kcal * mult),
      protein_g: Math.round(nutrition.protein_g * mult * 10) / 10,
      carbs_g: Math.round(nutrition.carbs_g * mult * 10) / 10,
      fat_g: Math.round(nutrition.fat_g * mult * 10) / 10,
      fiber_g: Math.round(nutrition.fiber_g * mult * 10) / 10,
      logged_at: timeStr,
    };
    entries.unshift(entry);
    saveTodayLog(entries);
    renderTracker();
    showToast(`Logged ${dishName} (${entry.calories_kcal} kcal) to today's tracker`);
  }

  function renderTracker() {
    const entries = loadTodayLog();
    const goal = loadDailyGoal();
    goalInput.value = String(goal);
    trackerDateLabel.textContent = `Today · ${new Date().toLocaleDateString(undefined, {
      weekday: "short",
      month: "short",
      day: "numeric",
    })}`;

    const totals = entries.reduce(
      (acc, e) => {
        acc.kcal += e.calories_kcal;
        acc.protein += e.protein_g;
        acc.carbs += e.carbs_g;
        acc.fat += e.fat_g;
        acc.fiber += e.fiber_g;
        return acc;
      },
      { kcal: 0, protein: 0, carbs: 0, fat: 0, fiber: 0 }
    );

    const consumed = Math.round(totals.kcal);
    const diff = goal - consumed;
    navKcalBadge.textContent = `${consumed} / ${goal} kcal`;

    trackerConsumed.textContent = `${consumed} kcal`;
    trackerGoal.textContent = `${goal} kcal`;
    if (diff >= 0) {
      trackerRemainingLabel.textContent = "Remaining";
      trackerRemaining.textContent = `${diff} kcal`;
      trackerRemaining.className = "cal-figure accent";
    } else {
      trackerRemainingLabel.textContent = "Over Target";
      trackerRemaining.textContent = `+${Math.abs(diff)} kcal`;
      trackerRemaining.className = "cal-figure over";
    }

    const calPct = Math.min(100, (consumed / Math.max(1, goal)) * 100);
    trackerCalBar.style.width = `${calPct}%`;
    trackerCalBar.classList.toggle("over-limit", consumed > goal);

    const setMacro = (txtEl, barEl, val, target) => {
      txtEl.textContent = `${val.toFixed(1)} / ${target} g`;
      barEl.style.width = `${Math.min(100, (val / target) * 100)}%`;
    };
    setMacro(macroProteinText, macroProteinBar, totals.protein, DAILY_REF.protein_g);
    setMacro(macroCarbsText, macroCarbsBar, totals.carbs, DAILY_REF.carbs_g);
    setMacro(macroFatText, macroFatBar, totals.fat, DAILY_REF.fat_g);
    setMacro(macroFiberText, macroFiberBar, totals.fiber, DAILY_REF.fiber_g);

    mealLogList.innerHTML = "";
    if (!entries.length) {
      mealLogEmpty.classList.remove("hidden");
      mealLogList.classList.add("hidden");
      return;
    }

    mealLogEmpty.classList.add("hidden");
    mealLogList.classList.remove("hidden");

    for (const item of entries) {
      const li = document.createElement("li");
      li.className = "meal-log-item";

      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "meal-title";
      title.textContent = `${item.display_name} (${item.multiplier}×)`;
      const meta = document.createElement("div");
      meta.className = "meal-meta";
      meta.textContent = `${item.logged_at} · ${item.grams} g · P ${item.protein_g}g · C ${item.carbs_g}g · F ${item.fat_g}g`;
      left.append(title, meta);

      const right = document.createElement("div");
      right.className = "meal-right";
      const kcal = document.createElement("span");
      kcal.className = "meal-kcal";
      kcal.textContent = `${item.calories_kcal} kcal`;
      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "meal-remove-btn";
      rmBtn.setAttribute("aria-label", `Remove ${item.display_name}`);
      rmBtn.textContent = "×";
      rmBtn.addEventListener("click", () => {
        saveTodayLog(loadTodayLog().filter((e) => e.id !== item.id));
        renderTracker();
      });
      right.append(kcal, rmBtn);

      li.append(left, right);
      mealLogList.appendChild(li);
    }
  }

  // Dish Library & Modal
  function renderLibraryFilterChips() {
    libraryFilterChips.innerHTML = "";
    for (const item of ALLERGEN_OPTIONS) {
      const btn = document.createElement("button");
      btn.type = "button";
      const active = libraryExcludedAllergens.has(item.key);
      btn.className = "chip" + (active ? " selected" : "");
      btn.textContent = `No ${item.label}`;
      btn.addEventListener("click", () => {
        if (libraryExcludedAllergens.has(item.key)) libraryExcludedAllergens.delete(item.key);
        else libraryExcludedAllergens.add(item.key);
        renderLibraryFilterChips();
        renderLibraryGrid();
      });
      libraryFilterChips.appendChild(btn);
    }
  }

  function renderLibraryGrid() {
    const q = (librarySearch.value || "").trim().toLowerCase();
    const filtered = allDishes.filter((d) => {
      if (q && !d.display_name.toLowerCase().includes(q) && !d.class_name.includes(q)) {
        return false;
      }
      for (const excluded of libraryExcludedAllergens) {
        if ((d.allergens || []).includes(excluded)) return false;
      }
      return true;
    });

    libraryGrid.innerHTML = "";
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "card empty-log";
      empty.style.gridColumn = "1 / -1";
      empty.textContent = "No dishes match your search and allergen filter.";
      libraryGrid.appendChild(empty);
      return;
    }

    for (const dish of filtered) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "dish-card";

      const top = document.createElement("div");
      top.className = "dish-card-top";
      const name = document.createElement("span");
      name.className = "dish-card-name";
      name.textContent = dish.display_name;
      const kcal = document.createElement("span");
      kcal.className = "dish-card-kcal";
      kcal.textContent = `${dish.calories_kcal} kcal`;
      top.append(name, kcal);

      const serving = document.createElement("div");
      serving.className = "dish-card-serving";
      serving.textContent = `${dish.serving_label} · P ${dish.protein_g}g · C ${dish.carbs_g}g · F ${dish.fat_g}g`;

      const tags = document.createElement("div");
      tags.className = "dish-allergen-tags";
      if (!dish.allergens || !dish.allergens.length) {
        const t = document.createElement("span");
        t.className = "allergen-tag free";
        t.textContent = "Free of 9 tracked allergens";
        tags.appendChild(t);
      } else {
        for (const key of dish.allergens) {
          const t = document.createElement("span");
          t.className = "allergen-tag";
          t.textContent = ALLERGEN_LABEL_MAP[key] || key;
          tags.appendChild(t);
        }
      }

      card.append(top, serving, tags);
      card.addEventListener("click", () => openDishModal(dish));
      libraryGrid.appendChild(card);
    }
  }

  async function openDishModal(dish) {
    modalDishTitle.textContent = dish.display_name;
    modalBody.innerHTML = `<p class="helper-text">Loading recipe and ingredient calorie breakdown...</p>`;
    dishModal.classList.remove("hidden");

    try {
      const [recRes, nutrRes] = await Promise.all([
        fetch(`/recipes/${encodeURIComponent(dish.class_name)}`),
        fetch(`/nutrition/${encodeURIComponent(dish.class_name)}`),
      ]);
      const recipe = recRes.ok ? await recRes.json() : null;
      const nutrition = nutrRes.ok ? await nutrRes.json() : null;

      modalBody.innerHTML = "";

      if (nutrition) {
        const nutrBox = document.createElement("div");
        nutrBox.className = "sub-card nutrition-card";
        nutrBox.innerHTML = `
          <div>
            <span class="eyebrow">Ingredient Calorie Calculation</span>
            <div class="kcal-headline">
              <span class="kcal-big">${nutrition.calories_kcal}</span>
              <span class="kcal-unit">kcal</span>
              <span class="kcal-serving">(${nutrition.serving_label})</span>
            </div>
            <span class="source-badge">${nutrition.source}</span>
          </div>
          <div class="macro-strip">
            <div class="macro-box"><span class="macro-label">Protein</span><strong class="macro-val">${nutrition.protein_g} g</strong></div>
            <div class="macro-box"><span class="macro-label">Carbs</span><strong class="macro-val">${nutrition.carbs_g} g</strong></div>
            <div class="macro-box"><span class="macro-label">Fat</span><strong class="macro-val">${nutrition.fat_g} g</strong></div>
            <div class="macro-box"><span class="macro-label">Fiber</span><strong class="macro-val">${nutrition.fiber_g} g</strong></div>
            <div class="macro-box macro-dv"><span class="macro-label">Daily Ref</span><strong class="macro-val">${Math.round((nutrition.calories_kcal / DAILY_REF.calories_kcal) * 100)}%</strong></div>
          </div>
          <div class="table-wrap">
            <table class="breakdown-table">
              <thead><tr><th>Ingredient</th><th class="num">Weight</th><th class="num">Ref / 100g</th><th class="num">Calories</th></tr></thead>
              <tbody class="modal-nutr-tbody"></tbody>
              <tfoot><tr><td colspan="2" class="formula-cell"><code>Weight (g) × Reference kcal/100g ÷ 100</code></td><td class="num total-label">Total Sum</td><td class="num total-val">${nutrition.calories_kcal} kcal</td></tr></tfoot>
            </table>
          </div>
        `;
        buildNutritionTableRows(nutrBox.querySelector(".modal-nutr-tbody"), nutrition, 1);

        const logBtn = document.createElement("button");
        logBtn.type = "button";
        logBtn.className = "btn-primary btn-log";
        logBtn.textContent = "+ Log to Daily Calorie Tracker";
        logBtn.addEventListener("click", () => {
          logMeal(dish.display_name, dish.class_name, nutrition, 1);
          closeDishModal();
        });
        nutrBox.appendChild(logBtn);
        modalBody.appendChild(nutrBox);
      }

      if (recipe) {
        const recBox = document.createElement("div");
        recBox.className = "sub-card";
        recBox.innerHTML = `
          <div>
            <span class="eyebrow">Recipe Guide</span>
            <p class="sub-card-desc">${recipe.description}</p>
            <div class="meta-strip">
              <span class="pill-meta">Prep: ${recipe.prep_time_min} min</span>
              <span class="pill-meta">Cook: ${recipe.cook_time_min} min</span>
              <span class="pill-meta">Yield: ${recipe.servings}</span>
            </div>
          </div>
          <div class="recipe-columns">
            <div><h4 class="mini-heading">Ingredients</h4><ul class="checklist modal-ing"></ul></div>
            <div><h4 class="mini-heading">Instructions</h4><ol class="steps-list modal-steps"></ol></div>
          </div>
        `;
        const ingUl = recBox.querySelector(".modal-ing");
        for (const ing of recipe.ingredients) {
          const li = document.createElement("li");
          li.className = "checklist-item";
          const span = document.createElement("span");
          span.textContent = `• ${ing}`;
          li.appendChild(span);
          ingUl.appendChild(li);
        }
        const stepsOl = recBox.querySelector(".modal-steps");
        for (const st of recipe.steps) {
          const li = document.createElement("li");
          li.textContent = st;
          stepsOl.appendChild(li);
        }
        modalBody.appendChild(recBox);
      }
    } catch {
      modalBody.innerHTML = `<p class="inline-error">Failed to load dish details.</p>`;
    }
  }

  function closeDishModal() {
    dishModal.classList.add("hidden");
  }

  async function loadDishes() {
    try {
      const res = await fetch("/dishes");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      allDishes = await res.json();
      allDishes.sort((a, b) => a.display_name.localeCompare(b.display_name));
      for (const d of allDishes) {
        dishDisplayMap[d.class_name] = d.display_name;
      }
      renderLibraryGrid();
    } catch {
      libraryGrid.innerHTML = `<div class="card empty-log">Could not load dish library.</div>`;
    }
  }

  // Event Listeners
  navTabs.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  dropZone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    if (!selectedFile) fileInput.click();
  });

  dropZone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !selectedFile) {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-active");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-active");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files[0] : null;
    if (file) setSelectedFile(file);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) setSelectedFile(fileInput.files[0]);
  });

  changeFileBtn.addEventListener("click", () => fileInput.click());
  clearFileBtn.addEventListener("click", clearSelectedFile);

  clearAllergensBtn.addEventListener("click", () => {
    selectedAllergens.clear();
    saveAllergens();
    renderAllergenChips();
  });

  analyzeBtn.addEventListener("click", runAnalysis);

  portionButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentMultiplier = Number(btn.dataset.mult) || 1;
      portionButtons.forEach((b) => b.classList.toggle("active", b === btn));
      const nutr = currentResult && currentResult.predData && currentResult.predData.nutrition;
      if (nutr) renderNutrition(nutr, currentMultiplier);
    });
  });

  logMealBtn.addEventListener("click", () => {
    if (!currentResult || !currentResult.predData || !currentResult.predData.nutrition) return;
    const p = currentResult.predData;
    logMeal(formatDishName(p.class_name, p.display_name), p.class_name, p.nutrition, currentMultiplier);
  });

  browseLibraryBtn.addEventListener("click", () => switchTab("library"));

  goalForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = Number(goalInput.value);
    if (Number.isFinite(val) && val >= 800 && val <= 6000) {
      saveDailyGoal(val);
      renderTracker();
      showToast(`Daily calorie goal updated to ${Math.round(val)} kcal`);
    }
  });

  clearLogBtn.addEventListener("click", () => {
    saveTodayLog([]);
    renderTracker();
    showToast("Cleared today's meal log");
  });

  librarySearch.addEventListener("input", renderLibraryGrid);
  modalCloseBtn.addEventListener("click", closeDishModal);
  dishModal.addEventListener("click", (e) => {
    if (e.target === dishModal) closeDishModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !dishModal.classList.contains("hidden")) closeDishModal();
  });

  function init() {
    renderAllergenChips();
    renderLibraryFilterChips();
    updateAnalyzeButton();
    renderTracker();
    checkHealth();
    loadDishes();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
