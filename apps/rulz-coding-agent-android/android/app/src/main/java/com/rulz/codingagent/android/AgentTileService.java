package com.rulz.codingagent.android;

import android.app.PendingIntent;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.service.quicksettings.Tile;
import android.service.quicksettings.TileService;

/**
 * Quick Settings tile: the agent's state (from ConnectionService, so live only while the app stays
 * connected in the background). Tapping it opens the app on the project.
 */
public class AgentTileService extends TileService {

    /** The state word the tile and the widget show; null state means the background connection isn't running. */
    static String stateWord(String state) {
        if ("working".equals(state)) return "Working";
        if ("waiting".equals(state)) return "Waiting for you";
        if ("paused".equals(state)) return "Paused";
        if ("offline".equals(state)) return "Not connected";
        return "Idle";
    }

    /** Asks Android to call onStartListening again so the tile redraws. */
    static void refresh(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return;
        TileService.requestListeningState(context, new ComponentName(context, AgentTileService.class));
    }

    @Override
    public void onStartListening() {
        super.onStartListening();
        update();
    }

    /** The computer the tile shows now: a tap opens that one, even if another one needs the owner more since. */
    private String shownComputer = "";

    private void update() {
        Tile tile = getQsTile();
        if (tile == null) return;
        String[] now = ConnectionService.agentState();
        shownComputer = now == null ? "" : now[2];
        String label = getString(R.string.tile_label);
        String word;
        if (now == null) {
            tile.setState(Tile.STATE_INACTIVE);
            word = getString(R.string.tile_not_connected);
        } else {
            tile.setState(Tile.STATE_ACTIVE);
            word = stateWord(now[0]);
        }
        String project = now == null || now.length < 2 ? null : now[1];
        boolean hasProject = project != null && !project.trim().isEmpty();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            // The subtitle holds the state and the project on one line.
            tile.setLabel(label);
            tile.setSubtitle(hasProject ? word + " · " + project.trim() : word);
        } else {
            // Android 7-9 have no subtitle: the label itself carries the state.
            tile.setLabel(word);
        }
        tile.updateTile();
    }

    @Override
    public void onClick() {
        super.onClick();
        // Opens the computer the tile shows (the one that needs the owner most).
        Intent open = ConnectionService.openIntent(this, "status", shownComputer).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            PendingIntent pending = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
            startActivityAndCollapse(pending);
        } else {
            startActivityAndCollapse(open);
        }
    }
}
