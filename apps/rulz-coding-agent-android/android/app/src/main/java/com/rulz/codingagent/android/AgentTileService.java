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

    private void update() {
        Tile tile = getQsTile();
        if (tile == null) return;
        String[] now = ConnectionService.agentState();
        tile.setLabel(getString(R.string.tile_label));
        if (now == null) {
            tile.setState(Tile.STATE_INACTIVE);
            setSubtitle(tile, getString(R.string.tile_not_connected));
        } else {
            tile.setState(Tile.STATE_ACTIVE);
            setSubtitle(tile, stateWord(now[0]));
        }
        tile.updateTile();
    }

    private static void setSubtitle(Tile tile, String subtitle) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) tile.setSubtitle(subtitle);
    }

    @Override
    public void onClick() {
        super.onClick();
        Intent open = ConnectionService.openIntent(this, "project").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            PendingIntent pending = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
            startActivityAndCollapse(pending);
        } else {
            startActivityAndCollapse(open);
        }
    }
}
