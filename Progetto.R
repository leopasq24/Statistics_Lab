# ==============================================================================
# PROGETTO: Analisi Comportamentale e Rischio Accademico (Mensa Universitaria)
# SCRIPT: Data Processing, EDA, FAMD, Predictive Modeling & Survival Analysis
# ==============================================================================

# ==========================================
# 0. SETUP E LIBRERIE
# ==========================================
# Svuota l'ambiente e imposta il seed per la riproducibilità
rm(list=ls())
set.seed(2026)
setwd("/Users/pietro/Desktop/Sant'Anna/LabStatAppl")

# Data Manipulation & Visualization
library(tidyverse)
library(lubridate)
library(haven)
library(ggplot2)
library(gridExtra)
library(summarytools)
library(GGally)

# Multivariate Analysis
library(FactoMineR)
library(factoextra)

# Modeling & Machine Learning
library(caret)
library(randomForest)
library(glmnet)
library(pROC)
library(nnet)
library(arules)
library(arulesViz)

# Survival Analysis
library(survival)
library(survminer)


# ==========================================
# 1. CARICAMENTO E DATA CLEANING (Livello Pasto)
# ==========================================
cat("\n--- FASE 1: DATA CLEANING E FEATURE ENGINEERING ---\n")

dataset <- read_csv("dataset.csv", show_col_types = FALSE) %>%
  select(-`...1`)

# Creazione variabile dummy 'italian' e rimozione duplicati
dataset_clean <- dataset %>%
  mutate(italian = ifelse(is.na(zip_birth_place), 0, 1)) %>%
  distinct() %>%
  group_by(ID, meal_year) %>%
  mutate(count_year = n()) %>%
  ungroup()

# ==========================================
# 2. FEATURE ENGINEERING LONGITUDINALE
# ==========================================
df_fe <- dataset_clean %>%
  mutate(meal_date = ymd(meal_date)) %>%
  filter(user_type == "Student") %>%
  arrange(ID, meal_date) %>%
  group_by(ID) %>%
  mutate(
    # Definizione della dinamica accademica dello studente
    first_status = first(on_track),
    last_status = last(on_track),
    track_dynamics = case_when(
      first_status == "On track" & last_status == "On track" ~ "Sempre In Corso",
      first_status == "Not on track" & last_status == "Not on track" ~ "Sempre Fuori Corso",
      first_status == "On track" & last_status == "Not on track" ~ "Switch a Fuori Corso",
      first_status == "Not on track" & last_status == "On track" ~ "Switch a In Corso",
      TRUE ~ "Altro"
    ),
    meal_sequence_number = row_number(),
    days_from_first_meal = as.numeric(difftime(meal_date, first(meal_date), units = "days"))
  ) %>%
  ungroup() %>%
  # Creazione covariate categoriali aggregate
  mutate(
    meal_time_band = case_when(
      meal_hour < 12 ~ "Presto",
      meal_hour >= 12 & meal_hour <= 13 ~ "Regolare",
      meal_hour >= 14 ~ "Tardi"
    ),
    macro_area = case_when(
      str_detect(study_department, "SCIENZE AGRARIE|INGEGNERIA|FISICA|SCIENZE DELLA TERRA|CHIMICA|INFORMATICA|BIOLOGIA|MATEMATICA") ~ "STEM",
      str_detect(study_department, "FARMACIA|RICERCA TRASLAZIONALE|PATOLOGIA|SCIENZE VETERINARIE|MEDICINA") ~ "Medicina e Salute",
      str_detect(study_department, "ECONOMIA|SCIENZE POLITICHE|GIURISPRUDENZA") ~ "Scienze Sociali ed Economiche",
      str_detect(study_department, "FILOLOGIA|CIVILTA'") ~ "Umanistica",
      TRUE ~ "Altro"
    )
  )

# Recoding dei fattori per interpretabilità e per evitare errori nei modelli
df_fe_recoded <- df_fe %>%
  mutate(
    canteen_code = factor(canteen_code, levels = c("1","2","3","4","5","Canteen1","Canteen2","Canteen3","Canteen4","Canteen5"), 
                          labels = c("Canteen1","Canteen2","Canteen3","Canteen4","Canteen5","Canteen1","Canteen2","Canteen3","Canteen4","Canteen5")),
    meal_type = factor(meal_type, levels = c("1","2","3","4","Light meal 1","Light meal 2","Pizza/Sandwich","Full meal"), 
                       labels = c("Light meal 1","Light meal 2","Pizza/Sandwich","Full meal","Light meal 1","Light meal 2","Pizza/Sandwich","Full meal")),
    on_track = factor(on_track, levels = c("1","2","On track","Not on track"), labels = c("On track","Not on track","On track","Not on track")),
    course = factor(course, levels = c("1","2","4","5","Bachelor","Master degree","Degree","PhD"), 
                    labels = c("Bachelor","Master degree","Degree","PhD","Bachelor","Master degree","Degree","PhD")),
    user_type = factor(user_type, levels = c("1","2","Student","Foreign"), labels = c("Student","Foreign","Student","Foreign")),
    italian = factor(italian, levels = c(1, 0), labels = c("Italian", "Not italian"))
  )

cols_to_factor <- c("sex", "study_department", "macro_area", "meal_time_band", "track_dynamics", "code_birth_place", "birth_place")
df_final <- df_fe_recoded %>% 
  mutate(across(all_of(cols_to_factor), as.factor)) %>%
  select(-zip_birth_place, -code_birth_place) %>%
  # Standardizzazione
  mutate(
    calories_scaled = scale(calories)[,1],
    age_scaled = scale(age)[,1],
    meal_hour_scaled = scale(meal_hour)[,1],
    count_year_scaled = scale(count_year)[,1]
  )


# ==========================================
# 3. AGGREGAZIONE DATI (Livello Studente)
# ==========================================
# Risolve il problema della pseudo-replicazione (I.I.D. assumption)

get_mode <- function(x) {
  ux <- unique(na.omit(x))
  ux[which.max(tabulate(match(x, ux)))]
}

df_user <- df_final %>%
  # Isoliamo solo gli studenti utili per l'inferenza del rischio (escludiamo i già "Fuori Corso")
  filter(track_dynamics %in% c("Sempre In Corso", "Switch a Fuori Corso")) %>%
  group_by(ID) %>%
  summarise(
    # Target per modelli predittivi: Stabile (0) vs Rischio/Switch (1)
    target_switch = factor(
      ifelse(first(track_dynamics) == "Sempre In Corso", "Stabile", "Switch"),
      levels = c("Stabile", "Switch")
    ),
    # Variabile descrittiva % di aderenza
    perc_on_track = mean(on_track == "On track", na.rm = TRUE),
    
    # Feature Continue
    avg_calories = mean(calories, na.rm = TRUE),
    median_calories = median(calories, na.rm = TRUE),
    avg_age = mean(age, na.rm = TRUE),
    
    # Feature Categoriche
    mode_meal_type = get_mode(meal_type),
    mode_meal_time_band = get_mode(meal_time_band),
    mode_canteen = get_mode(canteen_code),
    course = first(course),
    macro_area = first(macro_area),
    italian = first(italian),
    sex = first(sex),
    registration_year = first(registration_year),
    
    total_meals = n(),
    .groups = "drop"
  )

cat(sprintf("Dataset validato: %d pasti collassati su %d studenti unici.\n", nrow(df_final), nrow(df_user)))


# ==========================================
# 4. ANALISI MULTIVARIATA (FAMD)
# ==========================================
cat("\n--- FASE 2: ANALISI DELLE COMPONENTI (FAMD) ---\n")

famd_data <- df_final %>%
  select(calories, age, meal_time_band, course, macro_area, italian, track_dynamics, meal_type, sex, on_track) %>%
  mutate(across(where(is.character), as.factor))

res.famd <- FAMD(famd_data, graph = FALSE)

# Plot Varianza e Variabili (Dim 1-2)
p_scree <- fviz_screeplot(res.famd, addlabels = TRUE, ylim = c(0, 30), main = "Scree Plot")
p_var_12 <- fviz_famd_var(res.famd, axes = c(1, 2), repel = TRUE, main = "Contributo Variabili (Dim 1 & 2)")
grid.arrange(p_scree, p_var_12, ncol = 2)

# ==========================================
# 5. INFERENZA STATISTICA E PATTERN MINING
# ==========================================
cat("\n--- FASE 5: INFERENZA E ASSOCIAZIONI ---\n")

# A. Regressione Multipla: L'impatto del decadimento accademico sulle abitudini caloriche
mod_cal_user <- glm(avg_calories ~ target_switch + avg_age + sex + macro_area + mode_meal_time_band + sex*macro_area, data = df_user)
cat("\nEffetto dello 'Switch' sulle Calorie Medie (p-value e stima):\n")
print(summary(mod_cal_user))

# B. Associazione Regole (Algoritmo Apriori)
df_apriori_user <- df_user %>%
  mutate(
    age_bin = cut(avg_age, breaks=c(0, 21, 24, 27, 100), labels=c("<22", "22-24", "25-27", "28+")),
    cal_bin = cut(avg_calories, breaks=3, labels=c("Basse", "Medie", "Alte"))
  ) %>%
  select(mode_meal_time_band, course, macro_area, italian, sex, mode_meal_type, target_switch, age_bin, cal_bin) %>%
  mutate(across(everything(), as.factor))

rules_user <- apriori(df_apriori_user, 
                      parameter = list(supp = 0.05, conf = 0.60, minlen = 2), 
                      appearance = list(rhs = c("target_switch=Stabile", "target_switch=Switch"), default = "lhs"),
                      control = list(verbose = FALSE))

cat("\nTop Regole Associative (ordinate per Lift):\n")
inspect(head(sort(rules_user, by = "lift"), 10))

# ==========================================
# 6. ANALISI DI SOPRAVVIVENZA (Time-to-Event)
# ==========================================
cat("\n--- FASE 6: SURVIVAL ANALYSIS ---\n")

surv_data <- df_final %>%
  filter(track_dynamics %in% c("Sempre In Corso", "Switch a Fuori Corso")) %>%
  group_by(ID) %>%
  summarise(
    time = max(days_from_first_meal, na.rm = TRUE),
    event = ifelse(first(track_dynamics) == "Switch a Fuori Corso", 1, 0),
    avg_calories = mean(calories, na.rm = TRUE),
    mode_meal_time_band = get_mode(meal_time_band),
    course = first(course),
    sex = first(sex),
    .groups = "drop"
  ) %>%
  mutate(cal_bin = factor(ntile(avg_calories, 3), labels = c("Basse", "Medie", "Alte")))

# Clean: Rimozione PhD (Zero eventi causano warning di verosimiglianza)
surv_data_clean <- as.data.frame(
  surv_data %>% filter(course != "PhD") %>% mutate(course = droplevels(course))
)

# A. Kaplan-Meier Grezze (Impatto Orario)
km_time <- survfit(Surv(time, event) ~ mode_meal_time_band, data = surv_data_clean)
p_km_time <- ggsurvplot(
  km_time, data = surv_data_clean, 
  pval = TRUE, conf.int = TRUE, risk.table = FALSE, 
  title = "Probabilità di restare In Corso per Orario del Pasto",
  xlab = "Giorni accademici", ylab = "Prob. di Sopravvivenza", palette = "jco",
  legend.title = "Orario Pasto:", legend.labs = c("Presto", "Regolare", "Tardi"),
  ggtheme = theme_minimal() + theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14))
)
print(p_km_time)

# B. Modello di Cox Proportional Hazards (Curve Aggiustate)
cox_model <- coxph(Surv(time, event) ~ cal_bin + mode_meal_time_band + course + sex, data = surv_data_clean)

# Plot Aggiustato per isolare il vero effetto dell'orario del pasto al netto della durata del corso
p_cox_time <- ggadjustedcurves(
  cox_model, data = surv_data_clean, 
  variable = "mode_meal_time_band", 
  title = "Sopravvivenza per Orario Pasto (Aggiustata per Calorie, Corso e Genere)",
  palette = "jco"
)
print(p_cox_time)

cat("\n--- PIPELINE ANALITICA COMPLETATA CON SUCCESSO ---\n")
