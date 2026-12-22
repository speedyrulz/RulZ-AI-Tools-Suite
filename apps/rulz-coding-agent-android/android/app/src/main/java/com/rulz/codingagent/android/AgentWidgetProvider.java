package com.rulz.codingagent.android;

import android.appwidget.AppWidgetManager;
import android.appwidget.AppWidgetProvider;
import android.content.ComponentName;
import android.content.Context;
import android.widget.RemoteViews;

/**
 * Home-screen widget: the agent's state and project (from ConnectionService, so live only while the app
 * stays connected in the background). Tapping it opens the app on the project.
 */
public class AgentWidgetProvider extends AppWidgetProvider {

    private static final int OK = 0xFF4ADE80;
    private static final int WARN = 0xFFFBBF24;
    private static final int ACCENT = 0xFFED000D;
    private static final int MUTED = 0xFFA3A3AB;

    @Override
    public void onUpdate(Context context, AppWidgetManager manager, int[] ids) {
        for (int id : ids) manager.updateAppWidget(id, build(context));
        // Also called every half hour (agent_widget_info.xml): if Android closed the app, nothing else corrects the
        // widget, and the tile is just as old.
        try {
            AgentTileService.refresh(context);
        } catch (RuntimeException e) {
            // The tile is an extra.
        }
    }

    /** Redraws every widget on the home screen. */
    static void refresh(Context context) {
        AppWidgetManager manager = AppWidgetManager.getInstance(context);
        int[] ids = manager.getAppWidgetIds(new ComponentName(context, AgentWidgetProvider.class));
        if (ids == null || ids.length == 0) return;
        manager.updateAppWidget(ids, build(context));
    }

    private static RemoteViews build(Context context) {
        RemoteViews views = new RemoteViews(context.getPackageName(), R.layout.agent_widget);
        String[] now = ConnectionService.agentState();
        String word;
        String project;
        int dot = MUTED;
        if (now == null) {
            word = context.getString(R.string.widget_not_connected);
            project = "";
        } else {
            word = AgentTileService.stateWord(now[0]);
            project = now[1];
            if ("working".equals(now[0])) dot = OK;
            else if ("waiting".equals(now[0])) dot = ACCENT;
            else if ("paused".equals(now[0])) dot = WARN;
        }
        views.setTextViewText(R.id.widget_state, word);
        views.setInt(R.id.widget_dot, "setColorFilter", dot);
        views.setTextViewText(R.id.widget_project, project);
        views.setViewVisibility(R.id.widget_project, project.isEmpty() ? android.view.View.GONE : android.view.View.VISIBLE);
        views.setOnClickPendingIntent(R.id.widget_root, ConnectionService.openApp(context, "status", now == null ? "" : now[2], 1));
        return views;
    }
}
