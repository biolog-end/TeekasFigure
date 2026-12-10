package dev.teekasfigure.verify;
import dev.teekasfigure.exporter.Localizations;
import dev.teekasfigure.exporter.DesktopIntegration;
import dev.teekasfigure.exporter.SceneTimeline;
import dev.teekasfigure.exporter.VideoRecorder;
import org.lwjgl.util.tinyfd.TinyFileDialogs;
import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.atomic.*;
public final class UiRegressionCheck {
    private static int passed;
    private static void check(boolean value,String description){if(!value)throw new AssertionError(description);passed++;System.out.println("PASS "+description);}
    public static void main(String[] args)throws Exception{
        check(Boolean.getBoolean("java.awt.headless"),"test runs with Minecraft's AWT setting");
        check(Localizations.fallback("teekasfigure.player.start","ru_ru").equals("Запустить сцену"),"Russian labels load directly from classpath without a resource-pack loader");
        check(Localizations.fallback("teekasfigure.player.start","en_us").equals("Start scene"),"English labels load directly from classpath");
        check(Localizations.fallback("teekasfigure.player.record","ru_ru").equals("Записать в MP4"),"Russian record button label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.record","en_us").equals("Record MP4"),"English record button label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.end_loop","ru_ru").equals("В конце видео: повторять заново"),"Russian loop option label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.end_pause","ru_ru").equals("В конце видео: пауза на последнем кадре"),"Russian pause-at-end option label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.end_loop","en_us").equals("At end of video: replay"),"English loop option label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.end_pause","en_us").equals("At end of video: pause on last frame"),"English pause-at-end option label loads from classpath");
        check(Localizations.fallback("teekasfigure.player.start","fr_fr").equals("Start scene"),"unsupported languages have readable English fallback");
        check(TinyFileDialogs.tinyfd_getGlobalChar("tinyfd_version")!=null,"Minecraft's native dialog library loads with AWT disabled (no dialog is opened)");
        Path base=Files.createTempDirectory(Path.of("build"),"ui-check-");
        Path root=base.resolve("экспорт с пробелами [1]");Files.createDirectories(root);
        Path old=root.resolve("mobs_top_20260918_100000"),latest=root.resolve("mobs_top_20260918_110000");
        Files.createDirectory(old);Files.createDirectory(latest);Files.createDirectory(root.resolve("unrelated"));
        check(DesktopIntegration.latestExport(root).equals(latest),"reopened export menu finds the latest top/front export");
        Path empty=base.resolve("empty");Files.createDirectory(empty);
        check(DesktopIntegration.latestExport(empty).equals(empty),"folder action works before the first export");
        var command=DesktopIntegration.folderCommand(latest,"Windows 11","C:\\Windows");
        check(command.size()==2 && command.get(0).endsWith("explorer.exe") && command.get(1).equals(latest.toAbsolutePath().toString()),"Explorer gets a separate literal Unicode path argument");
        check(DesktopIntegration.normalizeScene(latest).equals(latest.toAbsolutePath().resolve("scene.json")),"pasted or dropped scene folder resolves to scene.json");
        var rootJson=JsonParser.parseString("{\"schema_version\":1,\"source_name\":\"shrek_graded.mp4\",\"complete\":true,\"canvas_px\":[320,240],\"fps\":20,\"frame_count\":1,\"brushes\":[{}]}").getAsJsonObject();
        Files.writeString(latest.resolve("scene.json"),rootJson.toString());
        String row="[{\"brush_index\":0,\"entity_type\":\"minecraft:bat\",\"reference_size_blocks\":[2,2],\"depth_blocks\":1,\"pivot_blocks\":[0,0,0],\"yaw_offset_degrees\":180,\"pose\":\"bat_flying\"}]";
        Files.writeString(latest.resolve("minecraft_mapping.json"),row);
        Files.writeString(latest.resolve("frames.jsonl"),"{\"frame_index\":0,\"time_seconds\":0,\"shapes\":[{\"id\":1,\"brush_index\":0,\"original_colors\":true,\"opacity\":1,\"hue_turns\":0,\"saturation\":1,\"brightness\":1,\"size_px\":[32,32],\"center_px\":[160,120],\"rotation_radians\":0}]}\n");
        Path fakeResult=root.resolve("shrek_graded_result.mp4");
        Files.writeString(fakeResult,"audio");
        try(var scene=new SceneTimeline(latest.resolve("scene.json"),256,new AtomicBoolean(),new AtomicInteger())){
            check(!scene.frontView,"legacy mappings without an explicit view remain top-view scenes");
            check(scene.brushes[0].pose().equals("bat_flying") && scene.advanceTo(0).shapes().size()==1,"flying-bat pose survives scene decoding");
            check(VideoRecorder.outputPath(scene).equals(latest.toAbsolutePath().resolve("shrek_graded_minecraft.mp4")),"recorder places MP4 next to scene.json named after source media");
            check(fakeResult.toAbsolutePath().equals(VideoRecorder.findAudioSource(scene.folder,scene.sourceName)),"recorder finds neighbouring result MP4 for audio muxing");
            scene.cancel();try{scene.advanceTo(1);check(false,"cancelled timeline rejects further reads");}catch(java.io.IOException ignored){}
        }
        Files.writeString(latest.resolve("minecraft_mapping.json"),row.replace("\"pose\":\"bat_flying\"","\"pose\":\"bat_flying\",\"capture_view\":\"front\""));
        try(var scene=new SceneTimeline(latest.resolve("scene.json"),256,new AtomicBoolean(),new AtomicInteger())){
            check(scene.frontView,"front-view mapping selects the forward-facing stage and camera");
        }
        // Schema 2: one tropical fish in zlib-compressed binary, dyed orange with a black pattern.
        Files.writeString(latest.resolve("scene.json"),rootJson.toString().replace("\"schema_version\":1","\"schema_version\":2,\"frames_file\":\"frames.bin\""));
        Files.writeString(latest.resolve("minecraft_mapping.json"),"[{\"brush_index\":0,\"entity_type\":\"minecraft:tropical_fish\",\"reference_size_blocks\":[1,1],\"depth_blocks\":1,\"pivot_blocks\":[0,0,0],\"yaw_offset_degrees\":0,\"variant\":{\"pattern\":\"kob\"}}]");
        var shape=java.nio.ByteBuffer.allocate(12+42).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        shape.putLong(0).putInt(1).putLong(7).putShort((short)0).put((byte)2).putInt(160*64).putInt(120*64).putInt(32*64).putInt(32*64)
            .putShort((short)16384).put((byte)255).put((byte)0xF9).put((byte)0x80).put((byte)0x1D).put((byte)0x1D).put((byte)0x1D).put((byte)0x21)
            .putShort((short)0).putShort((short)1000).putShort((short)1000);
        var deflater=new java.util.zip.Deflater();deflater.setInput(shape.array());deflater.finish();
        byte[] packed=new byte[256];int length=deflater.deflate(packed);deflater.end();
        var bin=java.nio.ByteBuffer.allocate(8+4+length).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        bin.put(new byte[]{'T','K','F','S',2,0,0,0}).putInt(length).put(packed,0,length);
        Files.write(latest.resolve("frames.bin"),bin.array());
        Files.delete(latest.resolve("frames.jsonl"));
        try(var scene=new SceneTimeline(latest.resolve("scene.json"),256,new AtomicBoolean(),new AtomicInteger())){
            var fish=scene.advanceTo(0).shapes().get(0);
            check(fish.id()==7 && fish.x()==160 && fish.y()==120 && fish.size()==32,"schema-2 binary frames decode position and size");
            check(Math.abs(fish.rotation()-Math.PI/2)<1e-6,"schema-2 rotation is a quarter turn");
            check(fish.dyes()==(1|15<<4),"schema-2 two-tone colors map back to orange body and black pattern dyes");
            check(SceneTimeline.rawShapes(latest.resolve("scene.json"),0).get(0)[1]==(1|15<<4),"raw shape reader sees the same dyes");
        }
        // Remove only this test's newly created directory, never any game directory.
        try(var files=Files.walk(base)){for(var file:files.sorted(Comparator.reverseOrder()).toList())Files.delete(file);}
        System.out.println("UI regression checks passed: "+passed);
    }
}
