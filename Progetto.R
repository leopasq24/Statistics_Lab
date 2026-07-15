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
#setwd("/Users/pietro/Desktop/Sant'Anna/LabStatAppl")

# Data Manipulation & Visualization
library(tidyverse)
library(lubridate)
library(haven)
library(ggplot2)
library(gridExtra)
library(summarytools)
library(GGally)
library(corrplot)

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
library(rpart.plot)
library(vip)

# Survival Analysis
library(survival)
library(survminer)

# time series clustering
library(dtwclust)

# ==========================================
# 1. CARICAMENTO E DATA CLEANING (Livello Pasto)
# ==========================================
cat("\n--- FASE 1: DATA CLEANING E FEATURE ENGINEERING ---\n")

setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

dataset <- read_csv("./dataset.csv", show_col_types = FALSE) %>%
 select(-`...1`)

dim(dataset)

# Creazione variabile dummy 'italian' e rimozione duplicati
dataset_clean <- dataset %>%
  mutate(italian = ifelse(is.na(zip_birth_place), 0, 1)) %>%
  distinct() %>%
  group_by(ID, meal_year) %>%
  mutate(count_year = n()) %>%
  ungroup()

# ==========================================
# 2. ANALISI GRAFICA
# ==========================================
cat("\n--- FASE 2 (AGGIUNTO): AUTOMATED EDA (LOOP GRAFICI) ---\n")

# Estrazione dei nomi delle colonne continue
numeric_vars <- dataset_clean %>% 
  select(where(is.numeric)) %>% 
  select(-any_of(c("ID"))) %>% 
  names()

# Estrazione dei nomi delle colonne discrete, temporali o categoriali
categorical_vars <- dataset_clean %>% 
  select(where(is.character) | where(is.factor) | where(~ inherits(.x, "Date"))) %>% 
  names()

# A. Loop per le Variabili Numeriche -> Generazione Istogrammi
cat("Generazione istogrammi per le variabili numeriche...\n")
for (var in numeric_vars) {
  p <- ggplot(dataset_clean, aes(x = .data[[var]])) +
    geom_histogram(fill = "#4e79a7", color = "black", alpha = 0.7, bins = 30) +
    labs(
      title = paste("Distribuzione della variabile (Dati Grezzi):", var),
      x = var,
      y = "Frequenza"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5, size = 12),
      axis.title = element_text(size = 10)
    )
  print(p)
}

# B. Loop per le Variabili Categoriche -> Generazione Bar Chart
cat("Generazione bar chart per le variabili categoriche...\n")
for (var in categorical_vars) {
  num_levels <- n_distinct(dataset_clean[[var]], na.rm = TRUE)
  
  # Forziamo temporaneamente a factor nel grafico per gestire correttamente i codici numerici mascherati da testo
  p <- ggplot(dataset_clean, aes(x = factor(.data[[var]]), fill = factor(.data[[var]]))) +
    geom_bar(color = "black", alpha = 0.7) +
    labs(
      #title = paste("Frequenze per la variabile (Dati Grezzi):", var),
      x = var,
      y = "Conteggio"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5, size = 12),
      axis.title = element_text(size = 10),
      legend.position = "none"
    )
  
  # Ottimizzazione assi per variabili ad alta cardinalità (es. study_department o zip_birth_place se inclusa)
  if (num_levels > 4) {
    p <- p + coord_flip() + theme(axis.text.x = element_text(angle = 0, hjust = 1))
  } else {
    p <- p + theme(axis.text.x = element_text(angle = 45, hjust = 1))
  }
  print(p)
}

# 1. Calcolo dei record totali (frequenza di pasti) per ogni ID unico
student_counts <- dataset_clean %>%
  group_by(ID) %>%
  summarise(
    total_meals_per_student = n(),
    .groups = 'drop'
  )

# 2. Stampa delle metriche di sintesi in console
cat("\n--- ANALISI DEGLI STUDENTI UNICI ---\n")
cat(sprintf("Numero totale di studenti unici (ID): %d\n", nrow(student_counts)))
cat(sprintf("Numero totale di pasti (record nel dataset): %d\n\n", sum(student_counts$total_meals_per_student)))

cat("Sintesi statistica del numero di pasti per studente:\n")
print(summary(student_counts$total_meals_per_student))

# 3. Visualizzazione della distribuzione
ggplot(student_counts, aes(x = total_meals_per_student)) +
  geom_histogram(fill = "#2b5c8f", color = "black", alpha = 0.7, bins = 30) +
  #geom_vline(aes(xintercept = median(total_meals_per_student)), 
             #color = "red", linetype = "dashed", size = 1) +
  labs(
    #title = "Distribuzione della frequenza di presenza in mensa per studente",
    #subtitle = "La linea rossa tratteggiata indica la mediana dei pasti",
    x = "Numero totale di pasti per ogni studente (ID)",
    y = "Frequenza (Numero di Studenti)"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# 1. Prepariamo un dataset temporaneo ricodificato a livello di UTENTE UNICO (ID)
# Usiamo 'first' per catturare le caratteristiche anagrafiche/iniziali dell'utente
df_unique_users <- dataset_clean %>%
  mutate(
    sex = factor(sex, levels = c("M", "F"), labels = c("Male", "Female")),
    user_type = factor(user_type, levels = c("1","2","Student","Foreign"), 
                       labels = c("Student","Foreign","Student","Foreign"))
  ) %>%
  group_by(ID) %>%
  summarise(
    sex = first(sex),
    user_type = first(user_type), # Tipologia di utente
    .groups = "drop"
  )

# Funzione ausiliaria per generare i grafici con percentuali senza duplicare codice
plot_user_distribution <- function(data, variable, title_name, palette_colors) {
  # Calcolo delle frequenze e delle percentuali reali per utente
  df_dist <- data %>%
    filter(!is.na(.data[[variable]])) %>%
    count(.data[[variable]]) %>%
    mutate(percentage = n / sum(n) * 100)
  
  # Generazione del Bar Plot
  ggplot(df_dist, aes(x = .data[[variable]], y = percentage, fill = .data[[variable]])) +
    geom_bar(stat = "identity", color = "black", alpha = 0.7, width = 0.5) +
    geom_text(aes(label = sprintf("%.1f%%", percentage)), 
              vjust = -0.5, fontface = "bold", size = 4) +
    scale_fill_manual(values = palette_colors) +
    labs(
      title = paste("Distribuzione di", title_name, "(Livello Utente Unico)"),
      subtitle = paste("Totale utenti considerati:", sum(df_dist$n)),
      x = title_name,
      y = "Percentuale (%)"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
      plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
      axis.title = element_text(size = 11),
      legend.position = "none"
    )
}

# 2. Generazione e visualizzazione dei 3 Bar Plot richiesti
# A. Distribuzione del Sesso
p_sex <- plot_user_distribution(df_unique_users, "sex", "Sesso", c("Male" = "#4e79a7", "Female" = "#e15759"))
print(p_sex)

# B. Distribuzione della Tipologia Utente (user_type)
p_user <- plot_user_distribution(df_unique_users, "user_type", "Tipo Utente", c("Student" = "#59a14f", "Foreign" = "#b07aa1"))
print(p_user)

###
# Analisi cambi di corsi
###
df_dept_changes <- dataset %>%
  filter(!is.na(ID) & !is.na(study_department)) %>%
  group_by(ID) %>%
  summarise(
    n_departments = n_distinct(study_department),
    departments_list = paste(unique(study_department), collapse = " -> "),
    .groups = "drop"
  )

# 2. Isoliamo gli studenti che hanno cambiato dipartimento (n_departments > 1)
students_who_changed <- df_dept_changes %>%
  filter(n_departments > 1)

# 3. Calcolo delle metriche di sintesi
tot_students_raw <- nrow(df_dept_changes)
n_changed <- nrow(students_who_changed)
perc_changed <- (n_changed / tot_students_raw) * 100

# 4. Stampa dei risultati in console
cat("\n--- ANALISI SULLA MOBILITÀ DEI DIPARTIMENTI (DATI GREZZI) ---\n")
cat(sprintf("Numero totale di studenti unici analizzati: %d\n", tot_students_raw))
cat(sprintf("Numero di studenti che hanno CAMBIATO dipartimento: %d\n", n_changed))
cat(sprintf("Percentuale di studenti che hanno cambiato: %.2f%%\n", perc_changed))

# 5. Mostra un'anteprima degli studenti che hanno cambiato dipartimento
if(n_changed > 0) {
  cat("\nAnteprima dei primi 10 studenti con la relativa traiettoria di cambio:\n")
  print(head(students_who_changed %>% select(ID, n_departments, departments_list), 10))
} else {
  cat("\nNessuno studente ha cambiato dipartimento nel dataset iniziale.\n")
}

cat("\n--- FREQUENZA DELLE ROTTE DI CAMBIO SPECIFICHE ---\n")

if(n_changed > 0) {
  
  # 1. Ricostruiamo la timeline cronologica dei cambi a livello di dipartimento grezzo
  df_transitions_dept <- dataset %>%
    filter(!is.na(ID) & !is.na(study_department)) %>%
    arrange(ID, meal_date, meal_hour) %>% 
    select(ID, study_department) %>%
    distinct() %>% 
    group_by(ID) %>%
    mutate(
      Da = study_department,
      A = lead(study_department)
    ) %>%
    ungroup() %>%
    filter(!is.na(A) & Da != A)
  
  # 2. Classifica ordinata dei cambi per la console (Risolve il problema del troncamento delle tabelle larghe)
  classifica_cambi <- df_transitions_dept %>%
    count(Da, A, name = "Numero_Cambi") %>%
    group_by(Da) %>%
    mutate(Percentuale_Su_Partenza = (Numero_Cambi / sum(Numero_Cambi)) * 100) %>%
    ungroup() %>%
    arrange(desc(Numero_Cambi))
  
  cat("\nClassifica delle rotte di trasferimento più frequentate (Top 20):\n")
  print(head(as.data.frame(classifica_cambi), 20))
  
  # ============================================================================
  # VISUALIZZAZIONE GRAFICA: MATRICE QUADRATA COMPLETA (HEATMAP)
  # ============================================================================
  # Prepariamo i dati per il plot calcolando le frequenze per ogni incrocio esistente
  df_plot_dept <- df_transitions_dept %>% 
    count(Da, A) %>% 
    group_by(Da) %>% 
    mutate(prop = (n / sum(n)) * 100) %>%
    ungroup()
  
  p_flussi_dept <- ggplot(df_plot_dept, aes(x = A, y = Da, fill = n)) +
    geom_tile(color = "gray90", size = 0.1) +
    # Mostriamo il numero assoluto di cambi dentro la cella (solo se maggiori di 0 per non affollare il grafico)
    geom_text(aes(label = n), color = "black", size = 2.5, fontface = "bold") +
    # Scala di colori sfumata dal bianco al blu intenso
    scale_fill_gradient(low = "#f7fbff", high = "#2b5c8f", name = "Frequenza") +
    labs(
      #title = "Matrice dei Trasferimenti tra Dipartimenti Universitari",
      #subtitle = "Analisi dei flussi migratori basata sulla transizione dei singoli log storici dello studente",
      x = "Dipartimento di Arrivo (A)",
      y = "Dipartimento di Partenza (Da)"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5, size = 12),
      plot.subtitle = element_text(hjust = 0.5, size = 9, face = "italic"),
      # Ruotiamo i testi dell'asse X di 45 gradi per evitare che si sovrappongano essendo scritte lunghe
      axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1, size = 7, face = "bold"),
      axis.text.y = element_text(size = 7, face = "bold"),
      panel.grid = element_blank()
    )
  
  print(p_flussi_dept)
  
} else {
  cat("Nessun cambio rilevato tra i singoli dipartimenti nel dataset originario.\n")
}
cat("--- ANALISI RESET REGISTRATION_YEAR SU DATASET ORIGINALE ---\n")

# 1. IDENTIFICHIAMO GLI STUDENTI CHE HANNO EFFETTUATO UN CAMBIO
# Raggruppiamo per ID e contiamo quanti dipartimenti/corsi unici ha frequentato lo studente.
studenti_cambio <- dataset %>%
  group_by(ID) %>%
  summarise(
    Numero_Dipartimenti = n_distinct(study_department),
    Min_Registration_Year = min(registration_year, na.rm = TRUE),
    Max_Registration_Year = max(registration_year, na.rm = TRUE),
    Range_Anni = Max_Registration_Year - Min_Registration_Year,
    Ha_Anni_Mancanti = any(is.na(registration_year))
  ) %>%
  mutate(Stato_Studente = ifelse(Numero_Dipartimenti > 1, "Ha Cambiato", "Stabile"))

# 2. VERIFICA DELL'AZZERAMENTO REALE (Valori NA)
cat("\n1. Il cambio di percorso genera valori mancanti (NA) in registration_year?\n")
na_check <- studenti_cambio %>%
  group_by(Stato_Studente) %>%
  summarise(
    Totale_Studenti = n(),
    Studenti_Con_NA = sum(Ha_Anni_Mancanti),
    Percentuale_NA = (Studenti_Con_NA / Totale_Studenti) * 100
  )
print(na_check)

# 3. VERIFICA DELLA SOVRASCRITTURA (L'anno cambia tra un record e l'altro dello stesso studente?)
cat("\n2. Per chi ha cambiato, l'anno di immatricolazione è rimasto costante o è variato?\n")
cambi_effettivi <- studenti_cambio %>%
  filter(Stato_Studente == "Ha Cambiato")

variazione_anni <- cambi_effettivi %>%
  summarise(
    Totale_Con_Cambio = n(),
    Anni_Costanti = sum(Range_Anni == 0),
    Anni_Aggiornati = sum(Range_Anni > 0),
    Pct_Anni_Aggiornati = (Anni_Aggiornati / Totale_Con_Cambio) * 100
  )
print(variazione_anni)

# 4. GRAFICO DIAGNOSTICO
cat("\n3. Generazione del grafico di verifica...\n")
ggplot(studenti_cambio, aes(x = Stato_Studente, y = Range_Anni, fill = Stato_Studente)) +
  geom_violin(alpha = 0.6, trim = FALSE) +
  geom_boxplot(width = 0.1, fill = "white", outlier.colour = "red") +
  labs(
    title = "Variabilità di 'registration_year' per lo stesso studente",
    subtitle = "Se l'anno varia (> 0) per chi ha cambiato, il sistema aggiorna la data al momento del cambio",
    x = "Gruppo Studenti",
    y = "Differenza in anni tra i record (Max - Min)"
  ) +
  theme_minimal() +
  theme(legend.position = "none", plot.title = element_text(face = "bold"))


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

#===
# Analisi on track-not on track dynamics
#===
# 1. Isoliamo gli studenti unici (ID) con la loro dinamica temporale complessiva
# NOTA: Usiamo il dataset 'df_fe' (o 'df_final') dove hai già calcolato 'track_dynamics'
df_user_dynamics <- df_final %>%
  group_by(ID) %>%
  summarise(
    track_dynamics = first(track_dynamics),
    .groups = "drop"
  )

# 2. Calcolo dei conteggi e delle percentuali per la console
cat("\n--- ANALISI DELLE DINAMICHE DI REGOLARITÀ (ON_TRACK) ---\n")
dynamics_summary <- df_user_dynamics %>%
  count(track_dynamics) %>%
  mutate(percentage = n / sum(n) * 100)

print(dynamics_summary)

# Estraiamo i valori specifici per stamparli in modo leggibile
n_on_to_not <- sum(df_user_dynamics$track_dynamics == "Switch a Fuori Corso")
n_not_to_on <- sum(df_user_dynamics$track_dynamics == "Switch a In Corso")

cat(sprintf("\nStudenti che passano da 'On track' a 'Not on track': %d\n", n_on_to_not))
cat(sprintf("Studenti che passano da 'Not on track' a 'On track': %d\n", n_not_to_on))

# 3. Realizzazione del Bar Plot delle Dinamiche
ggplot(dynamics_summary, aes(x = track_dynamics, y = n, fill = track_dynamics)) +
  geom_bar(stat = "identity", color = "black", alpha = 0.7, width = 0.6) +
  # Aggiungiamo il testo con "Conteggio Assoluto (Percentuale %)" sopra ogni barra
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", n, percentage)), 
            vjust = -0.2, fontface = "bold", size = 3.5) +
  scale_fill_manual(values = c(
    "Sempre In Corso" = "#00BFC4", 
    "Sempre Fuori Corso" = "#F8766D", 
    "Switch a Fuori Corso" = "#e15759", 
    "Switch a In Corso" = "#59a14f",
    "Altro" = "#76b7b2"
  )) +
  labs(
    title = "Flussi Dinamici dello Stato Accademico degli Studenti",
    subtitle = paste("Analisi basata sulla storia completa di", sum(dynamics_summary$n), "studenti unici"),
    x = "Tipo di Traiettoria",
    y = "Numero di Studenti (Conteggio Assoluto)"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.text.x = element_text(angle = 15, hjust = 1, face = "bold"),
    legend.position = "none"
  )


# ====
# SCATTER PLOT TRA ETÀ E CALORIE (LIVELLO PASTO COMPLETO)
# ====

# Generazione del grafico a dispersione sull'intero dataset
ggplot(df_final, aes(x = age, y = calories)) +
  # Gestione dell'overplotting tramite trasparenza (alpha) e dimensione ridotta (size)
  geom_point(color = "#4e79a7", alpha = 0.15, size = 0.8) +
  
  # Linea di tendenza (Generalised Additive Model) per identificare il trend macro
  #geom_smooth(method = "gam", color = "#e15759", size = 1.2, se = TRUE) +
  
  labs(
    title = "Relazione tra Età dello Studente e Consumo Calorico",
    subtitle = paste("Analisi di dispersione globale basata su", nrow(df_final), "osservazioni"),
    x = "Età dello Studente (Anni)",
    y = "Calorie del Singolo Pasto"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11)
  )

# 

#

ggplot(df_final, aes(x = registration_year, y = calories)) +
  # Gestione dell'overplotting tramite trasparenza (alpha) e dimensione ridotta (size)
  geom_point(color = "#4e79a7", alpha = 0.15, size = 0.8) +
  
  # Linea di tendenza (Generalised Additive Model) per identificare il trend macro
  #geom_smooth(method = "gam", color = "#e15759", size = 1.2, se = TRUE) +
  
  labs(
    title = "Relazione tra Età dello Studente e Consumo Calorico",
    subtitle = paste("Analisi di dispersione globale basata su", nrow(df_final), "osservazioni"),
    x = "Anno di corso dello Studente",
    y = "Calorie del Singolo Pasto"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11)
  )
#==
# boxplot calorie divise per età e sesso
#==

df_boxplot_student <- df_final %>%
  filter(!is.na(age) & !is.na(sex)) %>%
  group_by(ID, age, sex) %>%
  summarise(median_calories = median(calories, na.rm = TRUE), .groups = "drop")

# 2. Generazione del Boxplot sulle mediane individuali
ggplot(df_boxplot_student, 
       aes(x = factor(age), y = median_calories, fill = sex)) +
  
  geom_boxplot(alpha = 0.7, outlier.alpha = 0.15, outlier.size = 0.7, width = 0.6) +
  
  # Palette coerente con i dati M/F reali
  scale_fill_manual(values = c("M" = "#4e79a7", "F" = "#e15759"),
                    labels = c("M" = "M", "F" = "F")) + 
  
  labs(
    #title = "Distribuzione del Consumo Calorico Mediano per Età e Sesso",
    #subtitle = paste("Analisi basata sulle mediane di", nrow(df_boxplot_student), "osservazioni studente-età"),
    x = "Età dello Studente (Anni)",
    y = "Calorie (Mediana Individuale)", # Aggiornato da "singolo pasto"
    fill = "Sesso:"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11),
    axis.text.x = element_text(face = "bold"),
    legend.position = "bottom"
  )


# 1. Aggregazione: calcoliamo la mediana delle calorie per ogni combinazione Studente-Età
df_cor_student <- df_final %>%
  filter(!is.na(age) & !is.na(calories)) %>%
  group_by(ID, age) %>%
  summarise(median_calories = median(calories, na.rm = TRUE), .groups = "drop")

# 2. Calcolo del Coefficiente di Correlazione di Pearson (Relazione Lineare)
cor_pearson <- cor(df_cor_student$age, df_cor_student$median_calories, method = "pearson")

# 3. Calcolo del Coefficiente di Correlazione di Spearman (Relazione Monotona/Non Lineare)
# Consigliato se la distribuzione delle calorie o dell'età non è perfettamente normale
cor_spearman <- cor(df_cor_student$age, df_cor_student$median_calories, method = "spearman")

# 4. Stampa dei risultati in console
cat("\n--- ANALISI DI CORRELAZIONE (LIVELLO STUDENTE-ETÀ) ---\n")
cat(sprintf("Numero di osservazioni (coppie studente-età): %d\n", nrow(df_cor_student)))
cat(sprintf("Coefficiente di correlazione di Pearson:  %.4f\n", cor_pearson))
cat(sprintf("Coefficiente di correlazione di Spearman: %.4f\n", cor_spearman))

# 5. Test di significatività statistica (p-value) per verificare se la correlazione è diversa da 0
cat("\nTest di significatività (Pearson):\n")
print(cor.test(df_cor_student$age, df_cor_student$median_calories, method = "pearson"))


#==
# Distribuzione canteen e study_department
#==
# 1. Aggregazione: Filtriamo e collassiamo per la coppia ID - Codice Mensa
# Questo garantisce che ogni studente pesi "1" per ogni mensa che frequenta
df_user_canteen <- df_final %>%
  filter(!is.na(canteen_code) & !is.na(study_department)) %>%
  group_by(ID, canteen_code) %>%
  summarise(
    study_department = first(study_department), # Dipartimento associato
    macro_area = first(macro_area),             # Macro area (opzione consigliata per i colori)
    .groups = "drop"
  )

# 2. Calcolo delle frequenze per ordinare le mense (dalla più alla meno frequentata)
canteen_order <- df_user_canteen %>%
  count(canteen_code) %>%
  arrange(desc(n)) %>%
  pull(canteen_code)

# Applichiamo l'ordinamento come fattore per forzare ggplot a mostrare l'ordine corretto
df_user_canteen <- df_user_canteen %>%
  mutate(canteen_code = factor(canteen_code, levels = canteen_order))


# ======
# A: Grafico colorato per MACRO AREA
# ======
p_macro <- ggplot(df_user_canteen, aes(x = canteen_code, fill = macro_area)) +
  # position = "stack" mostra sia la frequenza totale della mensa che le proporzioni interne
  geom_bar(position = "stack", color = "black", alpha = 0.8, width = 0.6) +
  scale_fill_viridis_d(option = "plasma", name = "Macro Area di Studio:") +
  labs(
    #title = "Frequentazione delle Mense per Singoli Studenti",
    #subtitle = "Mense ordinate per popolarità totale; segmenti colorati per Macro Area",
    x = "Codice Mensa",
    y = "Numero di Studenti Unici"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11),
    legend.position = "bottom"
  )

print(p_macro)


# ======
# B: Grafico colorato per STUDY_DEPARTMENT (Variabile originale)
# ======
# Nota: Avendo molti dipartimenti, la legenda laterale e lo stack potrebbero essere molto densi
p_dept <- ggplot(df_user_canteen, aes(x = canteen_code, fill = study_department)) +
  geom_bar(position = "stack", color = "black", alpha = 0.8, width = 0.6) +
  labs(
    #title = "Frequentazione delle Mense per Singoli Studenti",
    #subtitle = "Segmenti colorati per singolo Dipartimento (Study Department)",
    x = "Codice Mensa",
    y = "Numero di Studenti Unici",
    fill = "Dipartimento:"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11),
    legend.text = element_text(size = 7), # Riduce la dimensione del testo della legenda lunga
    legend.position = "right"
  )

print(p_dept)

# 1. Collassiamo il dataset a livello di coppia univoca ID - Mensa
df_user_canteen <- df_final %>%
  filter(!is.na(canteen_code) & !is.na(study_department)) %>%
  group_by(ID, canteen_code) %>%
  summarise(study_department = first(study_department), .groups = "drop")

# 2. Creiamo la tabella di contingenza (Mensa x Dipartimento)
contingency_table <- table(df_user_canteen$study_department, df_user_canteen$canteen_code)

# 3. Eseguiamo il test del Chi-Quadrato ed estraiamo i residui standardizzati
chisq_result <- chisq.test(contingency_table)
residuals_mat <- chisq_result$residuals

# 4. Trasformiamo la matrice dei residui in un dataframe leggibile per l'analisi
df_residuals <- as.data.frame(residuals_mat) %>%
  rename(study_department = Var1, canteen_code = Var2, standardized_residual = Freq)

# 5. Calcoliamo anche le percentuali reali (proporzione di dipartimento dentro ogni mensa)
# Questo ci serve per dare un contesto numerico all'anomalia
df_percentages <- df_user_canteen %>%
  group_by(canteen_code, study_department) %>%
  summarise(n_studenti = n(), .groups = "drop_last") %>%
  mutate(perc_in_canteen = (n_studenti / sum(n_studenti)) * 100)

# Uniamo i residui statistici con le percentuali reali
df_analysis <- df_residuals %>%
  inner_join(df_percentages, by = c("study_department", "canteen_code"))

# 6. ISOLAMENTO DEI VALORI ANOMALI (Soglia critica standard: |Residuo| > 2)
# Concentriamoci sulle anomalie positive (Dipartimenti fortemente sovra-rappresentati in una mensa)
anomalies <- df_analysis %>%
  filter(standardized_residual > 2) %>%
  arrange(canteen_code, desc(standardized_residual))

# Stampa in console dei valori anomali scoperti
cat("\n--- VALORI ANOMALI IDENTIFICATI (Soglia Residuo > 2) ---\n")
cat("Un residuo alto indica che la presenza del dipartimento in quella mensa è significativamente\n")
cat("maggiore rispetto a quanto ci si aspetterebbe dalla distribuzione media dell'ateneo.\n\n")

print(anomalies %>% select(canteen_code, study_department, n_studenti, perc_in_canteen, standardized_residual))


# ======
# VISUALIZZAZIONE: HEATMAP DEI RESIDUI PER COGLIERE LE ANOMALIE AL VOLO
# ======
ggplot(df_analysis, aes(x = canteen_code, y = study_department, fill = standardized_residual)) +
  geom_tile(color = "white", size = 0.2) +
  # Scala divergente: blu = sotto-rappresentato, rosso = valore anomalo (sovra-rappresentato)
  scale_fill_gradient2(low = "#4e79a7", mid = "white", high = "#e15759", 
                       midpoint = 0, name = "Residuo Standardizzato") +
  # Aggiungiamo il testo con la percentuale reale dentro ogni cella per facilitare la lettura
  geom_text(aes(label = sprintf("%.1f%%", perc_in_canteen)), size = 2.5, color = "black") +
  labs(
    title = "Mappa delle Anomalie di Frequentazione: Mense vs Dipartimenti",
    subtitle = "I quadranti rossi indicano attrazioni logistiche anomale (Residuo > 2).\nI valori nelle celle indicano la % di studenti di quel dipartimento nella mensa.",
    x = "Codice Mensa",
    y = "Dipartimento di Studio (Study Department)"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", size = 12, hjust = 0.5),
    plot.subtitle = element_text(size = 9, face = "italic", hjust = 0.5),
    axis.text.y = element_text(size = 7, face = "bold"),
    axis.text.x = element_text(face = "bold"),
    legend.position = "right"
  )

# 1. Selezione delle sole variabili numeriche attive e non ridondanti
# Escludiamo ID (univoco) e le variabili _scaled (collinearità perfetta)
numeric_data <- df_final %>%
  select(where(is.numeric)) %>%
  select(-any_of(c("ID")), -ends_with("_scaled"))

# 2. Calcolo della matrice di correlazione di Pearson
# Usiamo use = "complete.obs" per gestire in modo sicuro eventuali valori NA
cor_matrix <- cor(numeric_data, use = "complete.obs", method = "pearson")

# 3. Stampa della matrice numerica in console
cat("\n--- MATRICE DI CORRELAZIONE (VARIABILI NUMERICHE) ---\n")
print(round(cor_matrix, 3)) # Arrotondato a 3 cifre decimali per migliore lettura

# 4. Visualizzazione Grafica tramite Correlogramma
# Genera un grafico a mappa di calore dove il colore e la dimensione dei cerchi
# indicano la forza e la direzione della correlazione (Blu = Positiva, Rosso = Negativa)
corrplot(cor_matrix, 
         method = "circle",       # Rappresentazione visiva tramite cerchi
         type = "upper",          # Mostra solo la parte superiore triangolare (evita duplicati)
         order = "hclust",        # Raggruppa le variabili simili vicine tramite cluster gerarchico
         tl.col = "black",        # Colore dei testi delle etichette
         tl.srt = 45,             # Inclinazione del testo delle etichette a 45 gradi
         addCoef.col = "black",   # Inserisce il coefficiente numerico sopra il cerchio
         number.cex = 0.8,        # Dimensione del font dei coefficienti
         diag = FALSE)            # Nasconde la diagonale (correlazione di 1 con se stessa)


# ==========================================
# 3. AGGREGAZIONE DATI (Livello Studente)
# ==========================================
# Risolve il problema della pseudo-replicazione (I.I.D. assumption)

get_mode <- function(x) {
  ux <- unique(na.omit(x))
  ux[which.max(tabulate(match(x, ux)))]
}

df_user <- df_final %>%
  # Isoliamo solo gli studenti utili per l'inferenza del rischio (coerente con la scelta binaria)
  filter(track_dynamics %in% c("Sempre In Corso", "Switch a Fuori Corso")) %>%
  group_by(ID) %>%
  summarise(
    # Target binario: Stabile vs Switch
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
    
    # Feature Categoriche (Abitudini consolidate tramite Moda)
    mode_meal_type = get_mode(meal_type),
    mode_meal_time_band = get_mode(meal_time_band),
    mode_canteen = get_mode(canteen_code),
    
    # Nuova Variabile: Lo studente ha cambiato facoltà durante la sua storia?
    changed_department = factor(ifelse(n_distinct(study_department) > 1, "Si", "No"), levels = c("No", "Si")),
    
    # Caratteristiche fisse estratte dal primo record
    course = first(course),
    macro_area = first(macro_area),
    italian = first(italian),
    sex = first(sex),
    registration_year = first(registration_year),
    
    total_meals = n(),
    .groups = "drop"
  )

dim(df_user)

# --- SELEZIONE FEATURE PER IL MACHINE LEARNING ---
df_model_ready <- df_user %>%
  select(
    ID, 
    #avg_age,
    sex, # binaria
    target_switch, # binaria
    avg_calories, # numerica (reale)
    mode_canteen, # categorica
    macro_area, # categorica
    total_meals, # numerica (discreta)
    mode_meal_time_band, # categorica
    mode_meal_type, # categorica
    italian, # categorica
    changed_department# binaria
  )

# 2. Analisi testuale delle frequenze e calcolo dell'Imbalance Ratio
cat("\n--- ANALISI SQUILIBRIO DELLE CLASSI (TARGET) ---\n")
class_counts <- df_model_ready %>%
  count(target_switch) %>%
  mutate(
    Percentage = (n / sum(n)) * 100,
    Imbalance_Ratio = max(n) / n # Quante volte la classe maggioritaria supera le altre
  )

print(class_counts)

# Estrazione dei valori per il report
n_stabile <- class_counts$n[class_counts$target_switch == "Stabile"]
n_switch  <- class_counts$n[class_counts$target_switch == "Switch"]
perc_switch <- class_counts$Percentage[class_counts$target_switch == "Switch"]

cat(sprintf("\nLa classe di minoranza ('Switch') rappresenta il %.2f%% del dataset.\n", perc_switch))

# 3. Visualizzazione Grafica della distribuzione delle Classi
ggplot(class_counts, aes(x = target_switch, y = n, fill = target_switch)) +
  geom_bar(stat = "identity", color = "black", alpha = 0.8, width = 0.5) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", n, Percentage)), 
            vjust = -0.2, fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Stabile" = "#4e79a7", "Switch" = "#e15759")) +
  labs(
    title = "Distribuzione della Variabile Target per il Machine Learning",
    subtitle = "Verifica della presenza di Imbalanced Learning",
    x = "Stato dello Studente (Target)",
    y = "Numero di Studenti Unici"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    plot.subtitle = element_text(hjust = 0.5, size = 10, face = "italic"),
    axis.title = element_text(size = 11),
    legend.position = "none"
  )


# ==============================================================================
# PIPELINE DI MACHINE LEARNING: PREDICTION, TUNING & PERFORMANCE COMPARISON
# ==============================================================================
library(dplyr)
library(caret)
library(pROC)

# --- REQUISITI PREVENTIVI PER GLI ALGORITMI ---
# 1. Rimuoviamo l'ID che non è un predittore.
# 2. Forziamo il target ad essere un factor (richiesto per la classificazione).
# 3. caret richiede che i nomi dei livelli siano stringhe valide (non numeri).
df_ml <- df_model_ready %>%
  select(-ID) %>%
  mutate(target_switch = factor(target_switch, levels = c("Switch", "Stabile"))) %>%
  mutate(across(
  c(macro_area, mode_canteen, mode_meal_time_band, mode_meal_type, italian, changed_department), 
  ~ as.factor(str_replace_all(as.character(.), "[^[:alnum:]]", "_"))
  ))

# --- 1. SPLIT TRAIN / TEST (80% - 20%) ---
set.seed(2026)
train_index <- createDataPartition(df_ml$target_switch, p = 0.70, list = FALSE)
train_set   <- df_ml[train_index, ]
test_set    <- df_ml[-train_index, ]


# --- 2. CONFIGURAZIONE DEL TRAIN CONTROL (Cross-Validation & ROC Optimization) ---
# Usiamo la classProbs = TRUE per estrarre le probabilità necessarie per la curva ROC
fit_control <- trainControl(
  method = "cv",
  number = 5,                  # 5-fold Cross-Validation
  classProbs = TRUE,           # Calcola le probabilità per la ROC
  summaryFunction = twoClassSummary, # Abilita metriche ROC, Sens, Spec
  verboseIter = FALSE
)

# Funzione ausiliaria per valutare le performance e stampare Matrice e ROC
evaluate_model <- function(model_object, model_name, test_data) {
  cat(paste0("\n\n==================================================\n",
             " PERFORMANCE: ", toupper(model_name), "\n",
             "==================================================\n"))
  
  # Predict delle classi (per Confusion Matrix)
  preds_class <- predict(model_object, newdata = test_data)
  # Predict delle probabilità (per la curva ROC)
  preds_prob  <- predict(model_object, newdata = test_data, type = "prob")
  
  # 1. Stampa della Confusion Matrix e metriche collegate
  cm <- confusionMatrix(preds_class, test_data$target_switch, positive = "Switch")
  print(cm)
  
  # 2. Calcolo e calcolo della curva ROC
  roc_obj <- roc(test_data$target_switch, preds_prob$Switch, levels = c("Stabile", "Switch"))
  cat(sprintf("\nArea Under the ROC Curve (AUC): %.4f\n", auc(roc_obj)))
  
  # 3. Tracciamento del grafico ROC
  plot(roc_obj, main = paste("Curva ROC -", model_name), col = "#2b5c8f", lwd = 2)
  abline(a = 0, b = 1, linetype = "dashed", col = "gray")
  
  return(list(cm = cm, roc = roc_obj))
}


# ==============================================================================
# 3. ADDESTRAMENTO MODELLI CON HYPERPARAMETER TUNING
# ==============================================================================

# --- A. DECISION TREE (rpart) ---
# Tuning sul parametro di complessità 'cp' (Complexity Parameter)
cat("\nTraining Decision Tree con tuning di cp...\n")
set.seed(2026)
tune_grid_dt <- expand.grid(cp = seq(0.001, 0.05, by = 0.005))
model_dt_gini <- train(
  target_switch ~ ., data = train_set,
  method = "rpart",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_dt,
  parms = list(split = "gini"), # Forza l'uso dell'Indice di Gini
  control = rpart.control(minsplit = 10, maxdepth = 15) # Altri iperparametri strutturali
)
model_dt_entropy <- train(
  target_switch ~ ., data = train_set,
  method = "rpart",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_dt,
  parms = list(split = "information"), # Forza l'uso dell'Entropia
  control = rpart.control(minsplit = 10, maxdepth = 15)
)

cat("Massimo ROC ottenuto con Gini: ", max(model_dt_gini$results$ROC), "\n")
cat("Massimo ROC ottenuto con Entropia: ", max(model_dt_entropy$results$ROC), "\n")

# Scegliamo il modello vincitore per il tuo report
if(max(model_dt_gini$results$ROC) >= max(model_dt_entropy$results$ROC)) {
  model_dt <- model_dt_gini
  cat("-> Il modello ottimale utilizza il criterio: GINI\n")
} else {
  model_dt <- model_dt_entropy
  cat("-> Il modello ottimale utilizza il criterio: ENTROPIA (Information Gain)\n")
}
perf_dt <- evaluate_model(model_dt, "Decision Tree", test_set)



# 1. Grafico dell'Albero di Decisione Ottimale
# Estraiamo il modello rpart finale dal contenitore caret
final_tree <- model_dt$finalModel

cat("\nGenerazione del grafico dell'albero di decisione...\n")
riga_taglio <- min(3, nrow(final_tree$cptable)) 
cp_per_plot <- final_tree$cptable[riga_taglio, "CP"]

# Creiamo il nuovo oggetto albero "potato"
pruned_tree_for_plot <- prune(final_tree, cp = cp_per_plot)

cat("\nGenerazione del grafico dell'albero potato ad alta leggibilità...\n")

par(mar = c(1, 1, 3, 1)) 

rpart.plot(
  pruned_tree_for_plot,  # Passiamo il nuovo albero potato
  type = 4,            
  extra = 104,         
  under = TRUE,        
  box.palette = "RdBu",
  shadow.col = "gray", 
  main = "Decision Tree - Focus sui predittori principali (Pruned)"
)

# 2. Calcolo e Visualizzazione della Feature Importance
cat("Calcolo della Feature Importance per il Decision Tree...\n")
dt_importance <- varImp(model_dt, scale = TRUE)

# Stampa i valori numerici in console
print(dt_importance)

# Plot grafico dell'importanza delle variabili
ggplot(dt_importance, top = 5) + 
  geom_bar(stat = "identity", fill = "#4e79a7", color = "black", alpha = 0.8, width = 0.5) +
  labs(
    title = "Importanza delle Variabili (Feature Importance) - Decision Tree",
    subtitle = "Iperparametri ottimizzati tramite Cross-Validation",
    x = "Predittori",
    y = "Importanza Relativa (0-100)"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 12),
    plot.subtitle = element_text(hjust = 0.5, size = 9, face = "italic"),
    axis.title = element_text(size = 10),
    axis.text.y = element_text(face = "bold")
  )


# --- B. RANDOM FOREST (rf) ---
# Tuning sul parametro 'mtry' (numero di variabili estratte casualmente ad ogni split)
cat("\nTraining Random Forest con tuning di mtry...\n")
set.seed(2026)
tune_grid_rf <- expand.grid(mtry = c(2, 3, 4))
model_rf <- train(
  target_switch ~ ., data = train_set,
  method = "rf",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_rf,
  ntree = 250 # Numero di alberi nella foresta
)
perf_rf <- evaluate_model(model_rf, "Random Forest", test_set)


# --- C. ADABOOST (adaboost) ---
# Tuning sul numero di iterazioni (nIter) e metodo di combinazione (method)
cat("\nTraining AdaBoost (tramite pacchetto 'ada') con tuning...\n")
set.seed(2026)

# Il metodo 'ada' richiede 3 iperparametri per la griglia:
# iter: numero di alberi (equivalente a nIter)
# maxdepth: profondità dell'albero (AdaBoost usa alberi corti o "stumps")
# nu: learning rate o shrinkage (tasso di apprendimento)
tune_grid_ada <- expand.grid(
  iter = c(50, 100, 150),
  maxdepth = c(1, 2),     
  nu = c(0.1, 0.5)        
)

model_ada <- train(
  target_switch ~ ., data = train_set,
  method = "ada",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_ada,
  verbose = FALSE # Silenzia i log di addestramento intermedi
)

perf_ada <- evaluate_model(model_ada, "AdaBoost", test_set)

# 1. Estraiamo le probabilità continue sul test set (NON le etichette "Stabile"/"Switch")
prob_ada <- predict(model_ada, newdata = test_set, type = "prob")

# 2. Calcoliamo l'oggetto ROC sul test set
roc_obj <- roc(test_set$target_switch, prob_ada$Switch)

# 3. TROVIAMO LA SOGLIA OTTIMALE (Youden's Index)
# Questa funzione cerca il punto sulla curva ROC che massimizza (Sensibilità + Specificità)
best_threshold <- coords(roc_obj, "best", ret = "threshold")$threshold
cat(sprintf("La soglia matematica ottimale calcolata è: %.4f\n", best_threshold))

# 4. RICLASSIFICHIAMO usando la nuova soglia invece dello 0.5 di default
pred_labels_ottimali <- factor(
  ifelse(prob_ada$Switch >= best_threshold, "Switch", "Stabile"),
  levels = c("Switch", "Stabile")
)

# 5. Ricalcoliamo la Confusion Matrix con la nuova soglia
library(caret)
cm_ottimale <- confusionMatrix(pred_labels_ottimali, test_set$target_switch)

cat("\n--- NUOVE PERFORMANCE CON SOGLIA OTTIMIZZATA ---\n")
print(cm_ottimale$overall["Accuracy"])
print(cm_ottimale$byClass[c("Sensitivity", "Specificity")])

# ==============================================================================
# EXPLAINABILITY DEL MODELLO TOP-PERFORMER: ADABOOST
# ==============================================================================
library(shapviz)
library(kernelshap)
library(rpart)
library(rpart.plot)
library(dplyr)

cat("\n--- INIZIO EXPLAINABILITY SU ADABOOST (MODELLO TOP-PERFORMER) ---\n")
par(mar = c(1, 1, 3, 1)) # Reset margini grafici

# ------------------------------------------------------------------------------
# 1. GLOBAL SURROGATE TREE PER ADABOOST (CORRETTO)
# ------------------------------------------------------------------------------
cat("\n1. Generazione dell'Albero Surrogato per AdaBoost (con soglia ottimizzata)...\n")

train_surrogate_ada <- train_set

# 1. Estraiamo le PROBABILITÀ continue di AdaBoost sul Train Set
prob_ada_train <- predict(model_ada, newdata = train_set, type = "prob")

# 2. Applichiamo la SOGLIA OTTIMALE (best_threshold) calcolata precedentemente!
# Senza questo passaggio, R usa lo 0.5 di default che stravolge le predizioni
train_surrogate_ada$ada_predictions <- factor(
  ifelse(prob_ada_train$Switch >= best_threshold, "Switch", "Stabile"),
  levels = c("Switch", "Stabile")
)

# 3. Addestriamo l'albero surrogato per catturare la logica globale di AdaBoost
surrogate_tree_ada <- rpart(
  ada_predictions ~ . - target_switch, 
  data = train_surrogate_ada,
  method = "class",
  control = rpart.control(maxdepth = 4, cp = 0.01)
)

# Plot dell'albero surrogato
rpart.plot(
  surrogate_tree_ada,
  type = 4,
  extra = 104,
  under = TRUE,
  box.palette = "Purples", 
  shadow.col = "gray",
  main = "Global Surrogate Tree: Come ragiona AdaBoost (Corretto)"
)


# ------------------------------------------------------------------------------
# 2. SHAP ANALYSIS PER ADABOOST
# ------------------------------------------------------------------------------
cat("\n2. Calcolo dei Valori SHAP per AdaBoost...\n")

# Prepariamo i dati (matrice dei predittori)
X_train_df <- as.data.frame(train_set %>% select(-target_switch))

# Wrapper di predizione per AdaBoost: estrae la probabilità della classe "Switch"
prediction_wrapper_ada <- function(object, newdata) {
  preds <- predict(object, newdata = newdata, type = "prob")
  return(preds$Switch)
}

set.seed(2026)
# Definiamo il background data e il subset da spiegare (stessa logica di prima)
bg_X_ada <- X_train_df %>% sample_n(min(150, nrow(X_train_df)))
X_explain_ada <- X_train_df %>% sample_n(min(300, nrow(X_train_df)))

# Calcolo dei valori SHAP
ks_values_ada <- kernelshap(
  object = model_ada,
  X = X_explain_ada,
  bg_X = bg_X_ada,
  pred_fun = prediction_wrapper_ada
)

# Conversione per shapviz
shp_ada <- shapviz(ks_values_ada)

# Generazione del Summary Plot di SHAP
cat("Generazione del Summary Plot di SHAP per AdaBoost...\n")
sv_importance(shp_ada, kind = "beeswarm") +
  labs(
    title = "SHAP Summary Plot - AdaBoost (Top Performer)",
    subtitle = "Impatto delle Feature sulla probabilità di 'Switch' (Rischio Accademico)",
    x = "Valore SHAP (Impatto sulla predizione del modello)"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# --- D. BAGGING (treebag) ---
# Il bagging non ha iperparametri nativi stringenti da griglia (usa il campionamento Bootstrap)
cat("\nTraining Bagging Trees...\n")
set.seed(2026)
model_bag <- train(
  target_switch ~ ., data = train_set,
  method = "treebag",
  metric = "ROC",
  trControl = fit_control,
  nbagg = 100 # Numero di replicazioni bootstrap
)
perf_bag <- evaluate_model(model_bag, "Bagging", test_set)


# --- E. NEURAL NETWORK (nnet) ---
# Tuning su 'size' (numero di nodi nel livello nascosto) e 'decay' (regolarizzazione pesi)
cat("\nTraining Neural Network (Perceptron Multistrato) con tuning...\n")
set.seed(2026)
tune_grid_nn <- expand.grid(size = c(1, 3, 5), decay = c(0.1, 0.01, 0.001))
model_nn <- train(
  target_switch ~ ., data = train_set,
  method = "nnet",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_nn,
  trace = FALSE, # Nasconde i log dei pesi ad ogni epoca
  maxit = 500,    # Limite massimo di iterazioni di ottimizzazione
  preProcess = c("center", "scale")
)
perf_nn <- evaluate_model(model_nn, "Neural Network", test_set)

# ==============================================================================
# EXPLAINABILITY DELLA RETE NEURALE: SURROGATE TREE E SHAP ANALYSIS
# ==============================================================================
# Se non li hai installati, esegui: 
# install.packages(c("fastshap", "shapviz"))

library(shapviz)

# Raddoppiamo i margini grafici standard per sicurezza
par(mar = c(1, 1, 3, 1))

cat("\n--- INIZIO EXPLAINABILITY DELLA RETE NEURALE ---\n")

# ------------------------------------------------------------------------------
# 1. ADDESTRAMENTO DELL'ALBERO SURROGATO (SURROGATE MODEL)
# ------------------------------------------------------------------------------
cat("\n1. Generazione dell'Albero Surrogato...\n")

# Creiamo un dataset in cui il target NON sono le etichette reali,
# ma le classi predette dalla Rete Neurale (model_nn) sul Train Set
train_surrogate <- train_set
train_surrogate$nn_predictions <- predict(model_nn, newdata = train_set)

# Addestriamo l'albero per spiegare le predizioni della NN
surrogate_tree <- rpart(
  nn_predictions ~ . - target_switch, # Escludiamo il target reale
  data = train_surrogate,
  method = "class",
  control = rpart.control(maxdepth = 4, cp = 0.01) # Albero snello per la massima interpretabilità
)

# Plot dell'albero surrogato
rpart.plot(
  surrogate_tree,
  type = 4,
  extra = 104,
  under = TRUE,
  box.palette = "Oranges", # Colore dedicato al surrogato per distinguerlo dal DT originale
  shadow.col = "gray",
  main = "Global Surrogate Tree: Come ragiona la Rete Neurale"
)

# ------------------------------------------------------------------------------
# 1. GLOBAL SURROGATE TREE PER ADABOOST (CORRETTO)
# ------------------------------------------------------------------------------
cat("\n1. Generazione dell'Albero Surrogato per AdaBoost (con soglia ottimizzata)...\n")

train_surrogate_ada <- train_set

# 1. Estraiamo le PROBABILITÀ continue di AdaBoost sul Train Set
prob_ada_train <- predict(model_ada, newdata = train_set, type = "prob")

# 2. Applichiamo la SOGLIA OTTIMALE (best_threshold) calcolata precedentemente!
# Senza questo passaggio, R usa lo 0.5 di default che stravolge le predizioni
train_surrogate_ada$ada_predictions <- factor(
  ifelse(prob_ada_train$Switch >= best_threshold, "Switch", "Stabile"),
  levels = c("Switch", "Stabile")
)

# 3. Addestriamo l'albero surrogato per catturare la logica globale di AdaBoost
surrogate_tree_ada <- rpart(
  ada_predictions ~ . - target_switch, 
  data = train_surrogate_ada,
  method = "class",
  control = rpart.control(maxdepth = 4, cp = 0.01)
)

# Plot dell'albero surrogato
rpart.plot(
  surrogate_tree_ada,
  type = 4,
  extra = 104,
  under = TRUE,
  box.palette = "Purples", 
  shadow.col = "gray",
  main = "Global Surrogate Tree: Come ragiona AdaBoost (Corretto)"
)
# ==============================================================================
# 2. CALCOLO E SUMMARY PLOT DI SHAP (Alternativa stabile: kernelshap)
# ==============================================================================
library(kernelshap)

cat("\n2. Calcolo dei Valori SHAP (tramite kernelshap)...\n")

# 1. Prepariamo i dataset (devono essere data.frame puri)
X_train_df <- as.data.frame(train_set %>% select(-target_switch))

# 2. Funzione di predizione: restituisce solo il vettore numerico delle probabilità
prediction_wrapper <- function(object, newdata) {
  preds <- predict(object, newdata = newdata, type = "prob")
  return(preds$Switch) # Isoliamo la colonna di interesse
}

# 3. CAMPIONAMENTO PER SHAP (Best Practice)
# A differenza dei modelli ad albero, le Neural Network non hanno un metodo SHAP esatto (TreeSHAP).
# Usiamo Kernel SHAP, che è computazionalmente intenso.
set.seed(2026)

# a) Background Data: il dataset di riferimento usato per calcolare l'impatto (bastano 100-150 righe)
bg_X <- X_train_df %>% sample_n(min(150, nrow(X_train_df)))

# b) Dati da spiegare: Se il tuo dataset è enorme, calcolare SHAP su tutti gli studenti 
# potrebbe richiedere ore. Spieghiamo un campione rappresentativo (es. 300 studenti).
# Se il dataset è piccolo (< 1000 righe), si può usare tutto X_train_df.
# X_explain <- X_train_df %>% sample_n(min(300, nrow(X_train_df)))
X_explain <- X_train_df %>% sample_n(min(300, nrow(X_train_df)))

# 4. Calcolo effettivo dei valori di Shapley
ks_values <- kernelshap(
  object = model_nn,
  X = X_explain,
  bg_X = bg_X,
  pred_fun = prediction_wrapper
)

# 5. Convertiamo l'oggetto per la libreria shapviz
shp <- shapviz(ks_values)

# 6. Generazione del Summary Plot di SHAP (Beeswarm Plot)
cat("Generazione del Summary Plot di SHAP...\n")
sv_importance(shp, kind = "beeswarm") +
  labs(
    title = "SHAP Summary Plot - Neural Network",
    subtitle = "Impatto delle Feature sulla probabilità di 'Switch' (Rischio Accademico)",
    x = "Valore SHAP (Impatto sulla predizione del modello)"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))


# ==============================================================================
# F. GRADIENT BOOSTING MACHINE (GBM)
# ==============================================================================

cat("\nTraining Gradient Boosting Machine (GBM) con tuning...\n")
set.seed(2026)

# La griglia di GBM è molto simile a quella di XGBoost, ma usa la nomenclatura nativa
tune_grid_gbm <- expand.grid(
  n.trees = c(100, 200),          # Numero di alberi (equivalente a nrounds)
  interaction.depth = c(3, 5),    # Profondità degli alberi (equivalente a max_depth)
  shrinkage = c(0.05, 0.1),       # Learning rate (equivalente a eta)
  n.minobsinnode = 10             # Minimo numero di osservazioni nei nodi terminali
)

model_gbm <- train(
  target_switch ~ ., 
  data = as.data.frame(train_set),
  method = "gbm",
  metric = "ROC",
  trControl = fit_control,
  tuneGrid = tune_grid_gbm,
  verbose = FALSE # Silenzia i log di addestramento
)

perf_gbm <- evaluate_model(model_gbm, "Gradient Boosting (GBM)", test_set)

# ==============================================================================
# G. REGRESSIONE LOGISTICA (Baseline Lineare Interpretabile)
# ==============================================================================
cat("\nTraining Regressione Logistica...\n")
set.seed(2026)

# Nota: A differenza degli alberi, la regressione logistica standard non ha 
# iperparametri da ottimizzare (non c'è una tuneGrid), R calcolerà i coefficienti
# esatti tramite Massima Verosimiglianza (MLE).

model_logreg <- train(
  target_switch ~ ., 
  data = as.data.frame(train_set), # Manteniamo as.data.frame per sicurezza
  method = "glm",
  family = "binomial",             # Fondamentale: indica che il target è 0/1
  metric = "ROC",
  trControl = fit_control,
  
  # Applichiamo la standardizzazione come per la Rete Neurale!
  preProcess = c("center", "scale") 
)

# Valutazione tramite la tua funzione personalizzata
perf_logreg <- evaluate_model(model_logreg, "Regressione Logistica", test_set)

# --- EXTRA: ESTRAZIONE DEI COEFFICIENTI E P-VALUE ---
# Questa è la vera "magia" della regressione logistica rispetto ai modelli black-box
cat("\nSummary statistico della Regressione Logistica (P-value e Coefficienti):\n")
print(summary(model_logreg$finalModel))


# ==============================================================================
# 4. CONFRONTO FINALE DELLE CURVE ROC (PLOT CONGIUNTO)
# ==============================================================================
plot(perf_dt$roc, col = "#4e79a7", lwd = 2, main = "Confronto Curve ROC sul Test Set")
plot(perf_rf$roc, col = "#e15759", lwd = 2, add = TRUE)
plot(perf_ada$roc, col = "#59a14f", lwd = 2, add = TRUE)
plot(perf_bag$roc, col = "#b07aa1", lwd = 2, add = TRUE)
plot(perf_nn$roc, col = "#f28e2b", lwd = 2, add = TRUE)
plot(perf_gbm$roc, col = "#8c564b", lwd = 2, add = TRUE)
plot(perf_logreg$roc, col = "#9467bd", lwd = 2, add = TRUE)

legend("bottomright", 
       legend = c(
         paste("DT (AUC =", round(auc(perf_dt$roc), 3), ")"),
         paste("RF (AUC =", round(auc(perf_rf$roc), 3), ")"),
         paste("AdaBoost (AUC =", round(auc(perf_ada$roc), 3), ")"),
         paste("Bagging (AUC =", round(auc(perf_bag$roc), 3), ")"),
         paste("NN (AUC =", round(auc(perf_nn$roc), 3), ")"),
         paste("GBM (AUC =", round(auc(perf_gbm$roc), 3), ")"),
         paste("LR (AUC=", round(auc(perf_logreg$roc), 3), ")")
       ), 
       col = c("#4e79a7", "#e15759", "#59a14f", "#b07aa1", "#f28e2b"), 
       lwd = 2, cex = 0.8)



# ==========================================
# 4. PREPARAZIONE DATI E FAMD (VERSIONE CORRETTA)
# ==========================================
cat("\n--- FASE 5: ANALISI MULTIVARIATA (FAMD) SENZA RIDONDANZE ---\n")

# RECAP Dataset

colnames(df_final)

# Selezioniamo solo le variabili attive (pulite) e quelle illustrative
famd_data <- df_final %>%
  select(
    # --- VARIABILI ATTIVE CONTINUE
    calories, 
    age, 
    count_year, 
    
    # --- VARIABILI ATTIVE CATEGORIALI
    sex,
    italian,
    course,
    macro_area,
    meal_type,
    meal_time_band,
    canteen_code,
    on_track,        
    
    # --- VARIABILE ILLUSTRATIVA
    track_dynamics   
  ) %>%
  mutate(across(where(is.character), as.factor))

# Lanciamo la FAMD specificando che track_dynamics (colonna numero 11) è qualitativa supplementare
res.famd <- FAMD(famd_data, 
                 sup.var = 11, 
                 graph = FALSE)

# CORREZIONE: Rimosso main = "..." da dentro e aggiunto + labs() alla fine
p_var_12 <- fviz_famd_var(res.famd, axes = c(1, 2), repel = TRUE) +
  labs(
    title = "Contributo Variabili Selezionate (Dim 1 & 2)",
    subtitle = "Analisi FAMD ottimizzata senza ridondanze e collinearità"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 12))

# Ora la stampa andrà a buon fine senza generare errori
print(p_var_12)

# Plot Varianza e Variabili (Dim 1-2)
p_scree <- fviz_screeplot(res.famd, addlabels = TRUE, ylim = c(0, 30), main = "Scree Plot")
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

df_user <- df_final %>%
  # RIMOZIONE FILTRO: Ora teniamo tutti e 4 i casi di track_dynamics
  group_by(ID) %>%
  summarise(
    # Mappiamo direttamente i 4 pattern storici reali accumulati nel Feature Engineering
    user_trajectory = factor(
      first(track_dynamics), 
      levels = c("Sempre In Corso", "Sempre Fuori Corso", "Switch a Fuori Corso", "Switch a In Corso")
    ),
    
    # Variabile descrittiva % di aderenza
    perc_on_track = mean(on_track == "On track", na.rm = TRUE),
    changed_department = factor(ifelse(n_distinct(study_department) > 1, "Si", "No")),
    
    # Feature Continue
    avg_calories = mean(calories, na.rm = TRUE),
    median_calories = median(calories, na.rm = TRUE),
    avg_age = mean(age, na.rm = TRUE),
    
    # Feature Categoriche
    mode_meal_type = get_mode(meal_type),
    mode_meal_time_band = get_mode(meal_time_band),
    mode_canteen = get_mode(canteen_code),
    #course = first(course),
    macro_area = get_mode(macro_area),
    #italian = first(italian),
    birth_place = first(birth_place),
    sex = first(sex),
    #registration_year = first(registration_year),
    total_meals = n(),
    .groups = "drop"
  )

# Preparazione del dataset per Apriori con pulizia dei livelli
df_apriori_user <- df_user %>%
  mutate(
    # Discretizzazione delle calorie in 3 macro-fasce equilibrate
    cal_bin = cut(avg_calories, breaks = 3, labels = c("Basse", "Medie", "Alte"))
  ) %>%
  # Selezioniamo solo le feature qualitative di interesse e il target
  select(mode_meal_time_band, macro_area, birth_place, sex, mode_meal_type, user_trajectory, cal_bin) %>%
  # droplevels() elimina eventuali livelli ereditati ma non presenti fisicamente
  droplevels() %>%
  mutate(across(everything(), as.factor))

dim(df_user)

# Esecuzione dell'algoritmo Apriori
# Nota: ho abbassato leggermente il supporto a 0.03 per intercettare i "Sempre Fuori Corso"
rules_user <- apriori(
  df_apriori_user, 
  parameter = list(supp = 0.1, conf = 0.40, minlen = 2), 
  appearance = list(
    rhs = c("user_trajectory=Switch a Fuori Corso", "user_trajectory=Sempre Fuori Corso", "user_trajectory=Switch a In Corso"), 
    default = "lhs"
  ),
  control = list(verbose = FALSE)
)

# Controllo dei risultati in console (ordinate per Lift)
cat("\n--- REGOLE ASSOCIATIVE ESTRATTE PER IL RISCHIO ACCADEMICO ---\n")
if(length(rules_user) > 0) {
  inspect(head(sort(rules_user, by = "lift"), 15))
} else {
  cat("Nessuna regola trovata con gli attuali parametri di Supporto e Confidenza.\n")
}

# Esecuzione dell'algoritmo Apriori
# Nota: ho abbassato leggermente il supporto a 0.03 per intercettare i "Sempre Fuori Corso"
rules_user <- apriori(
  df_apriori_user, 
  parameter = list(supp = 0.1, conf = 0.40, minlen = 2), 
  appearance = list(
    rhs = c("user_trajectory=Sempre In Corso"), 
    default = "lhs"
  ),
  control = list(verbose = FALSE)
)

# Controllo dei risultati in console (ordinate per Lift)
cat("\n--- REGOLE ASSOCIATIVE ESTRATTE PER IL RISCHIO ACCADEMICO ---\n")
if(length(rules_user) > 0) {
  inspect(head(sort(rules_user, by = "lift"), 15))
} else {
  cat("Nessuna regola trovata con gli attuali parametri di Supporto e Confidenza.\n")
}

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

# ==============================================================================
# 7. TIMESERIES SHAPELETS ANALYSIS (Discriminazione Stabile vs Switch)
# ==============================================================================

cat("\n--- ANALISI DEL NUMERO DI PASTI PER TRAIETTORIA ACCADEMICA ---\n")

# 1. Calcolo del numero di pasti per ogni singolo studente
pasti_per_studente <- df_final %>%
  group_by(ID, track_dynamics) %>%
  summarise(numero_pasti = n(), .groups = "drop")

# 2. Statistiche descrittive aggregate per ogni traiettoria accademica
statistiche_pasti <- pasti_per_studente %>%
  group_by(track_dynamics) %>%
  summarise(
    Totale_Studenti = n(),
    Media_Pasti = round(mean(numero_pasti), 1),
    Mediana_Pasti = median(numero_pasti),
    Min_Pasti = min(numero_pasti),
    Max_Pasti = max(numero_pasti),
    SD_Pasti = round(sd(numero_pasti), 1)
  ) %>%
  arrange(desc(Mediana_Pasti)) # Ordiniamo per chi va in mensa più spesso

cat("\nStatistiche Descrittive:\n")
print(statistiche_pasti)

# 3. Visualizzazione grafica (Boxplot)
p_pasti <- ggplot(pasti_per_studente, aes(x = track_dynamics, y = numero_pasti, fill = track_dynamics)) +
  geom_boxplot(alpha = 0.7, outlier.colour = "red", outlier.shape = 16) +
  labs(
    title = "Distribuzione del Numero di Pasti per Traiettoria Accademica",
    subtitle = "Volume di frequentazione della mensa nei diversi profili studenteschi",
    x = "Traiettoria Accademica (track_dynamics)",
    y = "Numero Totale di Pasti Consumati"
  ) +
  theme_minimal() +
  scale_fill_brewer(palette = "Set2") +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", hjust = 0.5),
    plot.subtitle = element_text(face = "italic", hjust = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, face = "bold") # Inclinazione etichette
  )

print(p_pasti)

# 4. Verifica per l'errore dello Shapelet: Quanti hanno almeno 5 pasti?
cat("\nVerifica di eleggibilità per il Time Series Clustering (minimo 5 pasti):\n")
eleggibilita_shapelet <- pasti_per_studente %>%
  mutate(Idoneo_Shapelet = ifelse(numero_pasti >= 5, "Sì (>= 5)", "No (< 5)")) %>%
  group_by(track_dynamics, Idoneo_Shapelet) %>%
  summarise(Conteggio = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = Idoneo_Shapelet, values_from = Conteggio, values_fill = 0)

print(eleggibilita_shapelet)


library(dtwclust)

cat("\n--- FASE 7: ESTRAZIONE DEGLI SHAPELETS DISCRIMINANTI ---\n")

# ==============================================================================
# 1. FILTRAGGIO E PREPARAZIONE DELLE TRAIETTORIE TEMPORALI
# ==============================================================================
# Scegliamo una lunghezza standard per l'analisi (es. i primi 20 pasti consumati)
# Chi ha meno di 5 pasti viene escluso per evitare rumore.
lunghezza_target_serie <- 20
min_pasti_richiesti <- 5

df_traj_pulito <- df_final %>%
  # 1. IL TUO FILTRO: Teniamo fin da subito SOLO i due gruppi di nostro interesse
  filter(track_dynamics %in% c("Sempre In Corso", "Switch a Fuori Corso")) %>%
  
  arrange(ID, meal_date) %>%
  group_by(ID) %>%
  mutate(pasto_numero = row_number()) %>%
  filter(n() >= min_pasti_richiesti) %>%
  filter(pasto_numero <= lunghezza_target_serie) %>%
  ungroup()


# 2. Creazione della lista di serie temporali (vettori di calorie)
# Ora ogni studente ha una serie che va da un minimo di 5 a un massimo di 20 punti
series_list_cal <- split(df_traj_pulito$calories, df_traj_pulito$ID)

# ==============================================================================
# 2. RICOSTRUZIONE DIZIONARIO TARGET (MAPPING DA DF_USER)
# ==============================================================================
# Estratgiamo il target reale (user_trajectory) da df_user mappandolo sugli ID correnti
df_target_dizionario <- df_traj_pulito %>%
  select(ID, track_dynamics) %>%
  distinct()

# Vettore etichette sincronizzato
target_labels_all <- data.frame(ID = as.numeric(names(series_list_cal))) %>%
  left_join(df_target_dizionario, by = "ID") %>%
  pull(track_dynamics) %>%
  droplevels()

# ==============================================================================
# 3. INTERPOLAZIONE E NORMALIZZAZIONE DELLA MATRICE (Gestione lunghezze diverse)
# ==============================================================================
cat("Standardizzazione delle lunghezze (Reinterpolation) e Z-Score...\n")

# reinterpolate allunga matematicamente (tramite spline/interpolazione) le serie corte
# (es. chi ha 7 pasti viene portato a 20 mantenendo l'andamento della curva)
X_matrix_all <- reinterpolate(series_list_cal, new.length = lunghezza_target_serie)
X_matrix_all <- do.call(rbind, X_matrix_all)

# Applichiamo lo Z-score riga per riga per isolare solo la FORMA del comportamento alimentare
X_matrix_z_all <- t(apply(X_matrix_all, 1, scale))

# ==============================================================================
# 4. ESTRAZIONE DEGLI SHAPELETS PER LE CLASSI DI INTERESSE (Versione Sicura)
# ==============================================================================
set.seed(2026)

# 1. Isoliamo gli indici
id_switch_pure <- which(target_labels_all == "Switch a Fuori Corso")
id_stabile_pure <- which(target_labels_all == "Sempre In Corso")

# 2. CONTROLLO DI SICUREZZA (Quanti studenti abbiamo?)
cat(sprintf("\nStudenti 'Switch a Fuori Corso' validi per lo shapelet: %d\n", length(id_switch_pure)))
cat(sprintf("Studenti 'Sempre In Corso' validi per lo shapelet: %d\n", length(id_stabile_pure)))

if(length(id_switch_pure) == 0) {
  stop("ERRORE: Non ci sono studenti 'Switch' con almeno 5 pasti. Abbassa 'min_pasti_richiesti'.")
}

cat("Estrazione degli Shapelets discriminanti...\n")

# 3. ESTRAZIONE CON 'drop = FALSE' (Impedisce a R di convertire la matrice in vettore)
shapelet_switch_cal <- shape_extraction(
  X_matrix_z_all[id_switch_pure, , drop = FALSE], 
  centric = "uved"
)

shapelet_stabile_cal <- shape_extraction(
  X_matrix_z_all[id_stabile_pure, , drop = FALSE], 
  centric = "uved"
)
# ==============================================================================
# 5. CALCOLO DELLE DISTANZE VETTORIALIZZATE (C++) E NUOVO PLOT
# ==============================================================================
cat("Calcolo delle distanze dtw_basic...\n")

shapelet_switch_matrix <- matrix(shapelet_switch_cal, nrow = 1)
shapelet_stabile_matrix <- matrix(shapelet_stabile_cal, nrow = 1)

# Calcoliamo le distanze di tutti gli studenti dai due shapelets archetipici
dist_switch <- as.numeric(proxy::dist(X_matrix_z_all, shapelet_switch_matrix, method = "dtw_basic"))
dist_stabile <- as.numeric(proxy::dist(X_matrix_z_all, shapelet_stabile_matrix, method = "dtw_basic"))

# Dataset finale per la validazione privo di NA e focalizzato sui gruppi principali
df_validazione_shapelet <- data.frame(
  ID = as.numeric(names(series_list_cal)),
  Traiettoria_Reale = target_labels_all,
  Dist_S = dist_switch,
  Dist_A = dist_stabile
) %>%
  # Filtriamo per tenere nel grafico solo le carriere che vogliamo confrontare
  filter(Traiettoria_Reale %in% c("Sempre In Corso", "Switch a Fuori Corso")) %>%
  mutate(
    Traiettoria_Reale = droplevels(Traiettoria_Reale),
    Delta_Dist = Dist_S - Dist_A # Se < 0, somiglia di più al pattern di Switch
  )

# Generazione del Boxplot Diagnostico Pulito
ggplot(df_validazione_shapelet, aes(x = Traiettoria_Reale, y = Delta_Dist, fill = Traiettoria_Reale)) +
  geom_boxplot(alpha = 0.7, outlier.colour = "black", width = 0.5) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red", size = 1) +
  scale_fill_manual(values = c("Sempre In Corso" = "#00BFC4", "Switch a Fuori Corso" = "#F8766D")) +
  labs(
    title = "Validazione dello Shapelet Calorico Temporale",
    subtitle = "I valori sotto la linea rossa indicano maggiore somiglianza al pattern di Switch",
    x = "Traiettoria Accademica Reale dello Studente",
    y = "Delta Distanza DTW (Dist. Switch - Dist. Stabile)"
  ) +
  theme_minimal() +
  theme(legend.position = "none", plot.title = element_text(face = "bold", hjust = 0.5))





cat("\n--- RISPOSTA RQ2: ANALISI PRE/POST SWITCH --- \n")

# Funzione d'appoggio per la moda (se non l'hai già caricata)
get_mode <- function(v) {
  uniqv <- unique(na.omit(v))
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

# 1. ISOLIAMO IL PUNTO DI ROTTURA E CREIAMO LE FASI
# Lavoriamo SOLO sui soggetti che passano a Fuori Corso
df_switch_fasi <- df_final %>%
  filter(track_dynamics == "Switch a Fuori Corso") %>%
  arrange(ID, meal_date) %>%
  group_by(ID) %>%
  mutate(
    # Creiamo la variabile di Fase:
    # Finché on_track è "On track", siamo nel Pre-Switch. 
    # Quando diventa "Not on track", entriamo nel Post-Switch.
    Fase = factor(
      ifelse(on_track == "On track", "1_Pre-Switch", "2_Post-Switch"),
      levels = c("1_Pre-Switch", "2_Post-Switch")
    )
  ) %>%
  ungroup()

# 2. AGGREGAZIONE INTRA-SOGGETTO (Within-Subject)
# Calcoliamo le abitudini medie di ogni studente nelle due fasi distinte
df_pre_post <- df_switch_fasi %>%
  group_by(ID, Fase) %>%
  summarise(
    avg_cal_fase = mean(calories, na.rm = TRUE),
    mode_meal_fase = get_mode(meal_type),
    n_pasti_fase = n(),
    .groups = "drop"
  ) %>%
  # FONDAMENTALE: Teniamo solo gli studenti che hanno transazioni in ENTRAMBE le fasi 
  # (se uno va fuori corso e poi scompare dalla mensa, non possiamo fare il confronto)
  group_by(ID) %>%
  filter(n() == 2) %>%
  ungroup()

cat(sprintf("Studenti analizzabili in entrambe le fasi (Pre e Post): %d\n", n_distinct(df_pre_post$ID)))

# ==============================================================================
# A. ANALISI DELLE CALORIE (Paired T-Test / Wilcoxon)
# ==============================================================================
cat("\nTest Statistico sulle Calorie (Pre vs Post):\n")
# Riformattiamo i dati in formato "largo" per il test statistico appaiato
df_cal_wide <- df_pre_post %>%
  select(ID, Fase, avg_cal_fase) %>%
  pivot_wider(names_from = Fase, values_from = avg_cal_fase)

# Eseguiamo il test di Wilcoxon per dati appaiati
test_calorie <- wilcox.test(
  df_cal_wide$`1_Pre-Switch`, 
  df_cal_wide$`2_Post-Switch`, 
  paired = TRUE
)
print(test_calorie)

# Grafico: Paired Boxplot con linee di connessione
p_calorie <- ggplot(df_pre_post, aes(x = Fase, y = avg_cal_fase, fill = Fase)) +
  geom_boxplot(alpha = 0.5, outlier.shape = NA) +
  geom_line(aes(group = ID), color = "gray50", alpha = 0.3) + # Mostra lo spostamento del singolo studente
  geom_point(aes(color = Fase), size = 2, alpha = 0.8) +
  labs(
    title = "Evoluzione dell'Apporto Calorico: Pre vs Post Switch",
    subtitle = paste("P-value Wilcoxon Test:", format.pval(test_calorie$p.value, digits = 3)),
    x = "Fase della Carriera Accademica",
    y = "Calorie Medie (per studente)"
  ) +
  scale_fill_manual(values = c("1_Pre-Switch" = "#00BFC4", "2_Post-Switch" = "#F8766D")) +
  scale_color_manual(values = c("1_Pre-Switch" = "#00BFC4", "2_Post-Switch" = "#F8766D")) +
  theme_minimal() +
  theme(legend.position = "none", plot.title = element_text(face = "bold"))

print(p_calorie)

# ==============================================================================
# B. ANALISI DEL TIPO DI PASTO (Matrice di Transizione)
# ==============================================================================
cat("\nMatrice di Transizione per il Tipo di Pasto (meal_type):\n")

df_meal_wide <- df_pre_post %>%
  select(ID, Fase, mode_meal_fase) %>%
  pivot_wider(names_from = Fase, values_from = mode_meal_fase)

# Creiamo la tabella di contingenza delle migrazioni
trans_matrix <- table(
  Pre_Switch = df_meal_wide$`1_Pre-Switch`, 
  Post_Switch = df_meal_wide$`2_Post-Switch`
)
print(trans_matrix)

# Trasformiamo la matrice in un dataframe per GGPLOT (Heatmap)
df_trans <- as.data.frame(trans_matrix)

p_meal <- ggplot(df_trans, aes(x = Pre_Switch, y = Post_Switch, fill = Freq)) +
  geom_tile(color = "white", size = 1) +
  geom_text(aes(label = Freq), color = ifelse(df_trans$Freq > mean(df_trans$Freq), "white", "black"), size = 5, fontface = "bold") +
  scale_fill_gradient(low = "#f0f9e8", high = "#0868ac") +
  labs(
    title = "Matrice di Transizione del Tipo di Pasto",
    subtitle = "Come cambiano le preferenze (Moda) prima e dopo essere andati fuori corso",
    x = "Preferenza PRE-Switch",
    y = "Preferenza POST-Switch",
    fill = "N. Studenti"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_meal)
