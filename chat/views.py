import logging

from django.shortcuts import redirect, render

from .agent import run_agent

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Something went wrong. Please try again."


def chat_view(request):
    if request.method == "POST":
        user_message = request.POST.get("message", "").strip()

        if user_message:
            history = request.session.get("history", [])
            interaction_id = request.session.get("interaction_id")

            history.append({"role": "user", "text": user_message})

            try:
                answer, new_id = run_agent(user_message, interaction_id)
                request.session["interaction_id"] = new_id
            except Exception:
                # The details are for the server log only, never for the user.
                logger.exception("The agent failed to answer a message")
                answer = ERROR_MESSAGE

            history.append({"role": "agent", "text": answer})
            request.session["history"] = history
            
            # FORCE DJANGO TO SAVE SESSION DATA IMMEDIATELY
            request.session.modified = True
            request.session.save()

        return redirect("chat")

    return render(request, "chat.html", {
        "history": request.session.get("history", []),
    })



def reset_view(request):
    request.session.flush()
    return redirect("chat")
