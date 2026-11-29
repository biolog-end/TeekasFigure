package dev.teekasfigure.smoke;
import net.fabricmc.api.ClientModInitializer;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.gui.screen.GameMenuScreen;
import net.minecraft.world.level.LevelInfo;
import net.minecraft.world.GameMode;
import net.minecraft.world.GameRules;
import net.minecraft.world.Difficulty;
import net.minecraft.resource.DataConfiguration;
import net.minecraft.world.gen.GeneratorOptions;
import net.minecraft.world.gen.WorldPresets;
import dev.teekasfigure.exporter.ExportScreen;
import dev.teekasfigure.exporter.OrthoCamera;
import dev.teekasfigure.exporter.Participant;
import dev.teekasfigure.exporter.PlaybackWatchdog;
import dev.teekasfigure.exporter.SceneTimeline;
import dev.teekasfigure.exporter.WorldVideoPlayer;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.file.*;
import java.time.*;
import java.util.*;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.*;
import net.minecraft.client.util.ScreenshotRecorder;
import net.minecraft.entity.Entity;
import net.minecraft.entity.passive.LlamaEntity;
import net.minecraft.entity.passive.SheepEntity;
import net.minecraft.entity.passive.TropicalFishEntity;
import net.minecraft.util.DyeColor;
public final class SmokeMod implements ClientModInitializer {
    private int phase;
    private long start=System.currentTimeMillis();
    /** TF_SMOKE_SCENE=<scene.json>: play it instead of exporting, then compare the mobs' vanilla colors with the scene. */
    private final String scenePath=System.getenv("TF_SMOKE_SCENE");
    private long settled;
    private SceneTimeline scene;
    /** TF_RECORD_SCENE=<scene.json> TF_RECORD_OUT=<video.mp4> [TF_RECORD_SIZE=1600x900]: play the scene as the player screen does and record the view. */
    private final String recordPath=System.getenv("TF_RECORD_SCENE"),recordOut=System.getenv("TF_RECORD_OUT");
    private CompletableFuture<SceneTimeline> loading;
    private double[] framing;
    private volatile SceneRecorder recorder;
    private final AtomicLong recordStart=new AtomicLong();
    @Override public void onInitializeClient(){
        var worker=new Thread(() -> {while(true){try{Thread.sleep(500);MinecraftClient.getInstance().execute(() -> step(MinecraftClient.getInstance()));}catch(InterruptedException e){return;}}},"TF smoke driver");worker.setDaemon(true);worker.start();
        if(recordPath!=null){var pacer=new Thread(() -> {while(true){try{Thread.sleep(4);MinecraftClient.getInstance().execute(this::capture);}catch(InterruptedException e){return;}}},"TF record pacer");pacer.setDaemon(true);pacer.start();}
    }
    private void capture(){
        var r=recorder;
        if(r==null)return;
        try{r.capture(MinecraftClient.getInstance().getFramebuffer());}catch(Exception e){recorder=null;phase=99;e.printStackTrace();MinecraftClient.getInstance().scheduleStop();}
    }
    private void step(MinecraftClient client){
        try{
            if(System.currentTimeMillis()-start>(recordPath==null?600_000:3_600_000))throw new Exception("Smoke test timed out, phase "+phase);
            if(phase==0 && client.currentScreen instanceof TitleScreen){
                phase=1;
                var rules=new GameRules();rules.get(GameRules.DO_MOB_SPAWNING).set(false,null);
                if(recordPath!=null){rules.get(GameRules.DO_DAYLIGHT_CYCLE).set(false,null);rules.get(GameRules.DO_WEATHER_CYCLE).set(false,null);}
                client.createIntegratedServerLoader().createAndStart("tf-smoke-"+System.currentTimeMillis(),new LevelInfo("TF smoke",GameMode.CREATIVE,false,scenePath==null && recordPath==null?Difficulty.PEACEFUL:Difficulty.EASY,true,rules,DataConfiguration.SAFE_MODE),new GeneratorOptions(42,false,false),WorldPresets::createDemoOptions,client.currentScreen);
            } else if(phase==1 && client.world!=null && client.player!=null && client.currentScreen==null && recordPath!=null){
                phase=20;settled=System.currentTimeMillis();
                client.options.hudHidden=true;client.options.pauseOnLostFocus=false;
                client.options.getEnableVsync().setValue(false);client.options.getMaxFps().setValue(120);
                String[] size=System.getenv().getOrDefault("TF_RECORD_SIZE","1600x900").split("x");
                client.getWindow().setWindowedSize(Integer.parseInt(size[0]),Integer.parseInt(size[1]));
                var server=client.getServer();server.execute(() -> server.getOverworld().setTimeOfDay(6000));
            } else if(phase==20 && System.currentTimeMillis()-settled>2000){
                phase=21;
                // The framing and timeline the player screen would use for this window.
                framing=new double[]{client.options.getFov().getValue(),(double)client.getWindow().getFramebufferWidth()/Math.max(1,client.getWindow().getFramebufferHeight())};
                loading=CompletableFuture.supplyAsync(() -> {try{return new SceneTimeline(Path.of(recordPath),4096,new AtomicBoolean(),new AtomicInteger(),1.0,false,framing[0],framing[1]);}catch(Exception e){throw new CompletionException(e);}});
            } else if(phase==21 && loading.isDone()){
                phase=22;scene=loading.join();
                OrthoCamera.enabled=!scene.perspectiveCompensated;
                PlaybackWatchdog.arm(client.runDirectory.toPath());
                var server=client.getServer();var owner=client.player.getUuid();var timeline=scene;
                server.execute(() -> {WorldVideoPlayer.start(server,owner,timeline,false,framing[0],framing[1]);WorldVideoPlayer.pause(server);});
            } else if(phase==22){
                var status=WorldVideoPlayer.status;
                if(status!=null && status.error()!=null)throw new Exception(status.error());
                if(status!=null && status.paused() && !status.loading() && status.mobs()>0){phase=23;settled=System.currentTimeMillis();}
            } else if(phase==23 && System.currentTimeMillis()-settled>8000){
                phase=24;
                var framebuffer=client.getFramebuffer();
                recorder=new SceneRecorder(Path.of(recordOut),framebuffer.textureWidth,framebuffer.textureHeight,OrthoCamera.canvasPixels(framebuffer.textureWidth,framebuffer.textureHeight));
                var server=client.getServer();
                server.execute(() -> {WorldVideoPlayer.restart(server);recordStart.set(System.nanoTime());});
            } else if(phase==24 && recordStart.get()!=0){
                phase=25;recorder.begin(recordStart.get());
                System.out.println("TF_RECORD_START "+recorder.width+"x"+recorder.height+", "+scene.count+" frames at "+scene.fps+" fps");
            } else if(phase==25){
                var status=WorldVideoPlayer.status;
                if(status!=null && status.error()!=null)throw new Exception(status.error());
                if(System.nanoTime()-recordStart.get()>(long)(scene.count/scene.fps*1e9)+300_000_000L){
                    phase=26;var r=recorder;recorder=null;r.finish();
                    var server=client.getServer();server.execute(() -> WorldVideoPlayer.stop(server));
                    System.out.println("TF_RECORD_OK "+r.frames()+" frames written, "+(status==null?0:status.skipped())+" scene frames skipped");
                    client.scheduleStop();
                }
            } else if(phase==1 && client.world!=null && client.player!=null && client.currentScreen==null && scenePath!=null){
                phase=10;
                scene=new SceneTimeline(Path.of(scenePath),4096,new AtomicBoolean(),new AtomicInteger());
                var server=client.getServer();var owner=client.player.getUuid();
                server.execute(() -> WorldVideoPlayer.start(server,owner,scene));
            } else if(phase==10){
                // A video plays a few keyframes first, so reused mobs must have been repainted.
                var status=WorldVideoPlayer.status;
                if(status!=null && status.error()!=null)throw new Exception(status.error());
                if(status!=null && !status.loading() && status.mobs()>0 && status.frame()>=Math.min(scene.count-1,4)){
                    phase=11;settled=System.currentTimeMillis();
                    var server=client.getServer();
                    if(!status.paused())server.execute(() -> WorldVideoPlayer.pause(server));
                }
            } else if(phase==11 && System.currentTimeMillis()-settled>8000 && WorldVideoPlayer.status.paused() && !WorldVideoPlayer.status.loading()){
                phase=12;settled=System.currentTimeMillis();
                long line=WorldVideoPlayer.status.frame()*scene.interpolationStride;
                var server=client.getServer();
                var actual=new TreeMap<String,Integer>();
                server.submit(() -> {
                    for(Entity entity:server.getOverworld().iterateEntities())if(entity instanceof net.minecraft.entity.mob.MobEntity && Participant.owned(entity))actual.merge(look(entity),1,Integer::sum);
                }).join();
                var expected=expected(Path.of(scenePath),line,client.world);
                Path root=client.runDirectory.toPath().resolve("teekasfigure_exports");
                Files.createDirectories(root);
                // The client renders the body yaw, which vanilla resets for shulkers.
                int shulkers=0,rotated=0,unturned=0;
                for(Entity entity:client.world.getEntities())if(entity instanceof net.minecraft.entity.mob.ShulkerEntity shulker && Participant.owned(entity)){
                    shulkers++;
                    if(Math.abs(net.minecraft.util.math.MathHelper.wrapDegrees(shulker.getYaw()))>1)rotated++;
                    if(Math.abs(net.minecraft.util.math.MathHelper.wrapDegrees(shulker.bodyYaw-shulker.getYaw()))>1)unturned++;
                }
                boolean ok=expected.equals(actual) && unturned==0;
                Files.writeString(root.resolve("SMOKE_SCENE_REPORT.txt"),(ok?"OK":"MISMATCH")+" frame "+line+"\nshulkers "+shulkers+", rotated "+rotated+", body yaw off "+unturned+"\nexpected "+expected+"\nactual   "+actual+"\n");
                ScreenshotRecorder.saveScreenshot(client.runDirectory,"tf_smoke_scene.png",client.getFramebuffer(),text -> {});
                System.out.println((ok?"TF_SMOKE_SCENE_OK ":"TF_SMOKE_SCENE_MISMATCH ")+actual);
            } else if(phase==12 && System.currentTimeMillis()-settled>3000){
                phase=13;var server=client.getServer();server.execute(() -> WorldVideoPlayer.stop(server));client.scheduleStop();
            } else if(phase==1 && client.world!=null && client.player!=null && client.currentScreen==null){
                phase=2;var screen=new ExportScreen(new GameMenuScreen(true));client.setScreen(screen);
                // The same public action as the export button, after screen initialization.
                screen.startExport();
            } else if(phase==2){
                Path root=client.runDirectory.toPath().resolve("teekasfigure_exports");
                if(Files.isDirectory(root))try(var paths=Files.list(root)){
                    for(Path folder:paths.toList()){
                        Path manifest=folder.resolve("mob_mapping.json");
                        if(Files.exists(manifest) && Files.getLastModifiedTime(manifest).toMillis()>start && com.google.gson.JsonParser.parseString(Files.readString(manifest)).getAsJsonObject().get("complete").getAsBoolean()){
                            phase=3;Files.writeString(root.resolve("SMOKE_CAPTURE_OK.txt"),folder.toString());System.out.println("TF_SMOKE_CAPTURE_OK "+folder);client.scheduleStop();return;
                        }
                    }
                }
            }
        }catch(Exception e){phase=99;e.printStackTrace();client.scheduleStop();}
    }
    /** Vanilla colors of a colorable mob, as a scene names them, then its natural look. */
    private static String look(Entity entity){
        String natural=natural(entity),look;
        if(entity instanceof SheepEntity sheep)look="sheep "+sheep.getColor().getName();
        else if(entity.getType()==net.minecraft.entity.EntityType.LLAMA)look="llama "+(((LlamaEntity)entity).getCarpetColor()==null?"none":((LlamaEntity)entity).getCarpetColor().getName());
        else if(entity instanceof net.minecraft.entity.mob.ShulkerEntity shulker)look="shulker "+shulker.getVariant().map(DyeColor::getName).orElse("none");
        else if(entity instanceof TropicalFishEntity fish)look="fish "+fish.getVariant().asString()+" "+fish.getBaseColorComponents().getName()+" "+fish.getPatternColorComponents().getName();
        else look=natural.isEmpty()?"other":net.minecraft.registry.Registries.ENTITY_TYPE.getId(entity.getType()).getPath();
        return natural.isEmpty()?look:look+" "+natural;
    }
    /** A mob's natural look, read from Minecraft and named the way the exporter names it. */
    private static String natural(Entity entity){
        if(entity instanceof net.minecraft.entity.passive.HorseEntity horse)return horse.getVariant().asString()+(horse.getMarking()==net.minecraft.entity.passive.HorseMarking.NONE?"":"_"+horse.getMarking().name().toLowerCase(Locale.ROOT));
        if(entity instanceof net.minecraft.entity.passive.VillagerEntity villager)return net.minecraft.registry.Registries.VILLAGER_TYPE.getId(villager.getVillagerData().getType()).getPath();
        if(entity instanceof net.minecraft.entity.passive.PandaEntity panda)return panda.getProductGene().asString();
        if(entity instanceof TropicalFishEntity || !(entity instanceof net.minecraft.entity.VariantHolder<?> holder))return "";
        if(holder.getVariant() instanceof net.minecraft.registry.entry.RegistryEntry<?> entry)return entry.getKey().orElseThrow().getValue().getPath();
        return holder.getVariant() instanceof net.minecraft.util.StringIdentifiable value?value.asString():"";
    }
    /** The same looks read from one frame of a scene and its mob mapping. A brush without a natural look shows the one a new mob has. */
    private static Map<String,Integer> expected(Path manifest,long line,net.minecraft.world.World world)throws Exception{
        Path folder=manifest.getParent();
        var brushes=new HashMap<Integer,JsonObject>();
        for(var row:JsonParser.parseString(Files.readString(folder.resolve("minecraft_mapping.json"))).getAsJsonArray())brushes.put(row.getAsJsonObject().get("brush_index").getAsInt(),row.getAsJsonObject());
        var frame=JsonParser.parseString(Files.readAllLines(folder.resolve("frames.jsonl")).get((int)line)).getAsJsonObject();
        var looks=new TreeMap<String,Integer>();
        var fresh=new HashMap<String,String>();
        for(var element:frame.getAsJsonArray("shapes")){
            var shape=element.getAsJsonObject();var brush=brushes.get(shape.get("brush_index").getAsInt());
            var variant=brush.has("variant")?brush.getAsJsonObject("variant"):new JsonObject();
            String type=brush.get("entity_type").getAsString(),look;
            if(type.equals("minecraft:sheep"))look="sheep "+(variant.has("color")?variant.get("color").getAsString():"white");
            else if(type.equals("minecraft:llama"))look="llama "+(variant.has("color")?variant.get("color").getAsString():"none");
            else if(type.equals("minecraft:shulker"))look="shulker "+(variant.has("color")?variant.get("color").getAsString():"none");
            else if(type.equals("minecraft:tropical_fish")){
                var dyes=shape.getAsJsonArray("dyes");
                look="fish "+variant.get("pattern").getAsString()+" "+DyeColor.byId(dyes.get(0).getAsInt()).getName()+" "+DyeColor.byId(dyes.get(1).getAsInt()).getName();
            } else look="other";
            String natural=variant.has("variant")?variant.get("variant").getAsString():fresh.computeIfAbsent(type,t -> natural(net.minecraft.entity.EntityType.get(t).orElseThrow().create(world)));
            if(!natural.isEmpty())look=(look.equals("other")?type.substring(type.indexOf(':')+1):look)+" "+natural;
            looks.merge(look,1,Integer::sum);
        }
        return looks;
    }
}
