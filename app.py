"""Dashboard Streamlit : chat client à gauche, analyse interne à droite."""
import io
import os
import uuid

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("LEADGENIUS_API_URL", "http://127.0.0.1:8000/")

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="LeadGenius - Qualification",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- INITIALISATION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant", 
        "content": "Bien le bonjour ! Je suis l'IA de qualification. Décrivez le besoin client ou copiez un mail entrant."
    }]

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None

# --- HEADER ---
st.title("LeadGenius : Qualification Intelligente")
st.markdown("---")

# --- LAYOUT PRINCIPAL ---
col_chat, col_data = st.columns([1, 1], gap="large")

with col_chat:
    st.subheader("💬 Interaction Client")
    chat_container = st.container(height=500)
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

    # 2. Input Utilisateur
    if prompt := st.chat_input("Collez la demande du client ici..."):
        # Ajout message user
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.write(prompt)

        # Traitement IA
        with chat_container:
            with st.chat_message("assistant"):
                with st.status("Analyse du lead en cours...", expanded=True) as status:
                    st.write("Nettoyage des données...")
                    st.write("Calcul du scoring...")
                    
                    # Envoi de la requête à l'API
                    try:
                        ai_response = requests.post(
                            API_URL + "new_thread",
                            params={"message": prompt, "thread_id": st.session_state.thread_id},
                            timeout=120,
                        )
                        if ai_response.status_code == 200:
                            result = ai_response.json()
                            response_text = result.get('ai_response', "Réponse vide de l'API")
                            relevance = result.get('relevance')
                            
                            # On stocke tout pour le mode Dashboard
                            if relevance == "clair" or relevance == "peu_clair":
                                raw = result.get("raw_data", {})
                                st.session_state.current_analysis = {
                                    "summary": raw.get("suggested_reformulation") or result.get("relevance_reason"),
                                    "intent": relevance,
                                    "score_maturity": raw.get("maturity_score", 0),
                                    "urgency": (raw.get("urgency") or "moyenne").capitalize(),
                                    "potential": (raw.get("business_potential") or "moyen").capitalize(),
                                    "actions": ["Qualifier N1"] + [f"Action: {q}" for q in (raw.get("clarification_questions") or [])[:2]],
                                    "raw_data": raw,
                                    "relevance_reason": result.get("relevance_reason")
                                }
                            else:
                                st.session_state.current_analysis = None
                        else:
                            response_text = f"Erreur API ({ai_response.status_code})"
                            st.session_state.current_analysis = None
                    except Exception as e:
                        response_text = f"Erreur de connexion : {str(e)}"
                        st.session_state.current_analysis = None
                        
                    status.update(label="Analyse terminée !", state="complete", expanded=False)
                    
        # Ajout réponse IA à l'historique
        st.session_state.messages.append({"role": "assistant", "content": response_text})
        
        # Rerun pour mettre à jour la colonne de droite immédiatement
        st.rerun()

# --- COLONNE DE DROITE (DASHBOARD AGENT) ---
with col_data:
    st.subheader("Dashboard agent (non montré au client)")
    st.caption("Mode qualification interne - Non visible par le client")
    
    data = st.session_state.current_analysis
    
    if data:
        raw = data.get("raw_data", {})
        
        # --- LIGNE 1 : KPI TECHNIQUES ---
        kpi1, kpi2, kpi3 = st.columns(3)
        
        # Sécurité
        is_safe = raw.get("is_safe", True)
        kpi1.metric("Sécurité", "OK" if is_safe else "ALERTE", 
                   delta=None if is_safe else "Risque détecté", delta_color="inverse")
        
        # Maturité
        kpi2.metric("Score Maturité", f"{raw.get('maturity_score', 0)}/100")
        
        # Pertinence
        relevance = data.get("intent", "N/A")
        kpi3.metric("Pertinence", relevance)

        st.divider()

        # --- LIGNE 2 : BUSINESS & PRIORITÉ ---
        b1, b2 = st.columns(2)
        with b1:
            st.info(f"**Urgence :** {data.get('urgency')}")
            st.warning(f"**Potentiel :** {data.get('potential')}")
        with b2:
            st.success(f"**Intention :** {relevance}")
            st.write(f"**Justification :** {raw.get('scoring_justification', 'N/A')}")

        st.divider()

        # --- DÉTAILS IA ---
        with st.expander("🔍 Analyse détaillée de l'IA", expanded=True):
            st.write("**Reformulation suggérée :**")
            st.info(raw.get("suggested_reformulation", "Aucune reformulation nécessaire"))
            
            col_left, col_right = st.columns(2)
            with col_left:
                st.write("**Infos Manquantes :**")
                for info in raw.get("missing_info", []):
                    st.write(f"- {info}")
            
            with col_right:
                st.write("**Actions Recommandées :**")
                for action in data['actions']:
                    st.checkbox(action, value=True, key=f"agent_{action}")

        # --- JSON BRUT POUR DEBUG ---
        with st.expander("📄 Logs IA (Format JSON)"):
            st.json(raw)
            
        # --- EXPORT EXCEL ---
        df_export = pd.DataFrame([raw])
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
            df_export.to_excel(writer, index=False, sheet_name='Lead Qualifié')
            worksheet = writer.sheets['Lead Qualifié']
            for i, col in enumerate(df_export.columns):
                worksheet.set_column(i, i, 20)

        st.download_button(
            label="📥 Exporter Rapport Agent (Excel)",
            data=buffer,
            file_name='rapport_agent.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        
    else:
        st.info("👈 En attente d'une analyse pertinente pour afficher le dashboard...")