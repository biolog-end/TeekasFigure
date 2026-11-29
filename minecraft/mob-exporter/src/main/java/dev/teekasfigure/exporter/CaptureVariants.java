package dev.teekasfigure.exporter;

import com.google.gson.JsonObject;
import dev.teekasfigure.exporter.mixin.HorseVariantInvoker;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.EquipmentSlot;
import net.minecraft.entity.VariantHolder;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.mob.ShulkerEntity;
import net.minecraft.entity.passive.AxolotlEntity;
import net.minecraft.entity.passive.CatEntity;
import net.minecraft.entity.passive.CatVariant;
import net.minecraft.entity.passive.FoxEntity;
import net.minecraft.entity.passive.FrogEntity;
import net.minecraft.entity.passive.FrogVariant;
import net.minecraft.entity.passive.HorseColor;
import net.minecraft.entity.passive.HorseEntity;
import net.minecraft.entity.passive.HorseMarking;
import net.minecraft.entity.passive.LlamaEntity;
import net.minecraft.entity.passive.MooshroomEntity;
import net.minecraft.entity.passive.PandaEntity;
import net.minecraft.entity.passive.ParrotEntity;
import net.minecraft.entity.passive.RabbitEntity;
import net.minecraft.entity.passive.SheepEntity;
import net.minecraft.entity.passive.TropicalFishEntity;
import net.minecraft.entity.passive.VillagerEntity;
import net.minecraft.entity.passive.WolfEntity;
import net.minecraft.entity.passive.WolfVariants;
import net.minecraft.item.ItemStack;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.registry.Registries;
import net.minecraft.registry.RegistryKey;
import net.minecraft.registry.RegistryKeys;
import net.minecraft.registry.entry.RegistryEntry;
import net.minecraft.util.DyeColor;
import net.minecraft.util.Identifier;
import net.minecraft.util.StringIdentifiable;
import net.minecraft.village.VillagerType;

/** Vanilla color variants captured next to a mob's plain sprite. */
final class CaptureVariants {
    /**
     * One capture. {@code layer} captures go to {@code variant_layers/} and only
     * help to split a tinted sprite into its layers.
     */
    record Job(EntityType<?> type, String suffix, Consumer<MobEntity> apply, JsonObject variant, boolean layer) {}

    private static final Map<EntityType<?>, List<String>> NATURALS = new ConcurrentHashMap<>();

    private CaptureVariants() {
    }

    static void add(EntityType<?> type, List<Job> jobs) {
        if (type == EntityType.TROPICAL_FISH) {
            // Body and pattern are each tinted by one dye: a white/white capture
            // gives the shading, a white/black one tells pattern pixels apart.
            for (TropicalFishEntity.Variety pattern : TropicalFishEntity.Variety.values()) {
                String suffix = "__pattern_" + pattern.asString();
                JsonObject info = new JsonObject();
                info.addProperty("pattern", pattern.asString());
                int white = fishVariant(pattern.getId(), DyeColor.WHITE.getId(), DyeColor.WHITE.getId());
                int black = fishVariant(pattern.getId(), DyeColor.WHITE.getId(), DyeColor.BLACK.getId());
                jobs.add(new Job(type, suffix, mob -> paint(mob, white), info, false));
                jobs.add(new Job(type, suffix, mob -> paint(mob, black), null, true));
            }
            return;
        }

        // The first natural look is the plain capture.
        List<String> naturals = naturals(type);
        for (int natural = 0; natural < Math.max(naturals.size(), 1); natural++) {
            int index = natural;
            String name = natural == 0 ? null : naturals.get(natural);
            String suffix = name == null ? "" : "__variant_" + name;
            jobs.add(new Job(type, suffix, mob -> paint(mob, look(type, -1, -1, -1, index)), variant(name, null), false));
            if (type == EntityType.SHEEP) {
                for (DyeColor dye : DyeColor.values()) {
                    if (dye != DyeColor.WHITE) {
                        jobs.add(new Job(type, suffix + "__dye_" + dye.getName(), mob -> paint(mob, look(type, dye.getId(), -1, -1, index)), variant(name, dye), false));
                    }
                }
            } else if (type == EntityType.LLAMA || type == EntityType.SHULKER) {
                for (DyeColor dye : DyeColor.values()) {
                    jobs.add(new Job(type, suffix + "__dye_" + dye.getName(), mob -> paint(mob, look(type, dye.getId(), -1, -1, index)), variant(name, dye), false));
                }
            }
        }
    }

    /** The mapping's {@code variant}: a natural look and a dye, each optional; null for neither. */
    private static JsonObject variant(String natural, DyeColor dye) {
        if (natural == null && dye == null) {
            return null;
        }

        JsonObject info = new JsonObject();
        if (natural != null) {
            info.addProperty("variant", natural);
        }
        if (dye != null) {
            info.addProperty("color", dye.getName());
        }
        return info;
    }

    /**
     * Names of a type's natural looks, which take no dye or command: a horse's coat,
     * a cat's breed. The look a new mob has comes first; empty for types without them.
     */
    static List<String> naturals(EntityType<?> type) {
        return NATURALS.computeIfAbsent(type, CaptureVariants::listNaturals);
    }

    private static List<String> listNaturals(EntityType<?> type) {
        if (type == EntityType.HORSE) {
            List<String> names = new ArrayList<>();
            for (HorseColor color : HorseColor.values()) {
                for (HorseMarking marking : HorseMarking.values()) {
                    names.add(horse(color, marking));
                }
            }
            return names;
        } else if (type == EntityType.CAT) {
            return keys(
                CatVariant.BLACK, CatVariant.TABBY, CatVariant.RED, CatVariant.SIAMESE, CatVariant.BRITISH_SHORTHAIR, CatVariant.CALICO,
                CatVariant.PERSIAN, CatVariant.RAGDOLL, CatVariant.WHITE, CatVariant.JELLIE, CatVariant.ALL_BLACK
            );
        } else if (type == EntityType.WOLF) {
            return keys(
                WolfVariants.PALE, WolfVariants.SPOTTED, WolfVariants.SNOWY, WolfVariants.BLACK, WolfVariants.ASHEN,
                WolfVariants.RUSTY, WolfVariants.WOODS, WolfVariants.CHESTNUT, WolfVariants.STRIPED
            );
        } else if (type == EntityType.FROG) {
            return keys(FrogVariant.TEMPERATE, FrogVariant.WARM, FrogVariant.COLD);
        } else if (type == EntityType.RABBIT) {
            // The killer bunny comes only from commands.
            return names(Arrays.stream(RabbitEntity.RabbitType.values()).filter(t -> t != RabbitEntity.RabbitType.EVIL).toArray(StringIdentifiable[]::new));
        } else if (type == EntityType.PARROT) {
            return names(ParrotEntity.Variant.values());
        } else if (type == EntityType.AXOLOTL) {
            return names(AxolotlEntity.Variant.values());
        } else if (type == EntityType.FOX) {
            return names(FoxEntity.Type.values());
        } else if (type == EntityType.MOOSHROOM) {
            return names(MooshroomEntity.Type.values());
        } else if (type == EntityType.PANDA) {
            return names(PandaEntity.Gene.values());
        } else if (type == EntityType.LLAMA || type == EntityType.TRADER_LLAMA) {
            return names(LlamaEntity.Variant.values());
        } else if (type == EntityType.VILLAGER) {
            return Arrays.stream(new VillagerType[]{
                    VillagerType.PLAINS, VillagerType.DESERT, VillagerType.JUNGLE, VillagerType.SAVANNA, VillagerType.SNOW, VillagerType.SWAMP, VillagerType.TAIGA
                })
                .map(t -> Registries.VILLAGER_TYPE.getId(t).getPath())
                .toList();
        } else {
            return List.of();
        }
    }

    private static List<String> keys(RegistryKey<?>... keys) {
        return Arrays.stream(keys).map(key -> key.getValue().getPath()).toList();
    }

    private static List<String> names(StringIdentifiable[] values) {
        return Arrays.stream(values).map(StringIdentifiable::asString).toList();
    }

    private static String horse(HorseColor color, HorseMarking marking) {
        return marking == HorseMarking.NONE ? color.asString() : color.asString() + "_" + marking.name().toLowerCase(Locale.ROOT);
    }

    /** Index of a natural look name; -1 for an empty name. */
    static int natural(EntityType<?> type, String name) throws IOException {
        if (name.isEmpty()) {
            return -1;
        }

        int index = naturals(type).indexOf(name);
        if (index < 0) {
            throw new IOException("Unknown look of " + Registries.ENTITY_TYPE.getId(type) + ": " + name);
        }

        return index;
    }

    /** The mob's natural look as {@link #naturals} names it; empty for types without them. */
    static String naturalName(MobEntity mob) {
        if (naturals(mob.getType()).isEmpty()) {
            return "";
        } else if (mob instanceof HorseEntity horse) {
            return horse(horse.getVariant(), horse.getMarking());
        } else if (mob instanceof VillagerEntity villager) {
            return Registries.VILLAGER_TYPE.getId(villager.getVillagerData().getType()).getPath();
        } else if (mob instanceof PandaEntity panda) {
            return panda.getMainGene().asString();
        } else if (mob instanceof VariantHolder<?> holder) {
            return holder.getVariant() instanceof RegistryEntry<?> entry
                ? entry.getKey().orElseThrow().getValue().getPath()
                : ((StringIdentifiable)holder.getVariant()).asString();
        } else {
            return "";
        }
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void applyNatural(MobEntity mob, String name) {
        Identifier id = Identifier.ofVanilla(name);
        if (mob instanceof HorseEntity horse) {
            for (HorseColor color : HorseColor.values()) {
                for (HorseMarking marking : HorseMarking.values()) {
                    if (horse(color, marking).equals(name)) {
                        ((HorseVariantInvoker)horse).teekasfigure$setHorseVariant(color, marking);
                    }
                }
            }
        } else if (mob instanceof VillagerEntity villager) {
            villager.setVillagerData(villager.getVillagerData().withType(Registries.VILLAGER_TYPE.get(id)));
        } else if (mob instanceof PandaEntity panda) {
            // A recessive gene shows only when both genes carry it.
            PandaEntity.Gene gene = Arrays.stream(PandaEntity.Gene.values()).filter(g -> g.asString().equals(name)).findFirst().orElseThrow();
            panda.setMainGene(gene);
            panda.setHiddenGene(gene);
        } else if (mob instanceof CatEntity cat) {
            cat.setVariant(Registries.CAT_VARIANT.getEntry(id).orElseThrow());
        } else if (mob instanceof FrogEntity frog) {
            frog.setVariant(Registries.FROG_VARIANT.getEntry(id).orElseThrow());
        } else if (mob instanceof WolfEntity wolf) {
            wolf.setVariant(mob.getWorld().getRegistryManager().get(RegistryKeys.WOLF_VARIANT).getEntry(id).orElseThrow());
        } else if (mob instanceof VariantHolder holder && holder.getVariant() instanceof Enum<?> current) {
            for (Object value : current.getDeclaringClass().getEnumConstants()) {
                if (((StringIdentifiable)value).asString().equals(name)) {
                    holder.setVariant(value);
                }
            }
        }
    }

    /** Dye id of a vanilla dye name; -1 for an empty name. */
    static int dye(String name) throws IOException {
        if (name.isEmpty()) {
            return -1;
        }

        DyeColor dye = DyeColor.byName(name, null);
        if (dye == null) {
            throw new IOException("Unknown dye: " + name);
        }

        return dye.getId();
    }

    /** Id of a tropical fish pattern name; -1 for an empty name. */
    static int pattern(String name) throws IOException {
        if (name.isEmpty()) {
            return -1;
        }

        for (TropicalFishEntity.Variety variety : TropicalFishEntity.Variety.values()) {
            if (variety.asString().equals(name)) {
                return variety.getId();
            }
        }

        throw new IOException("Unknown tropical fish pattern: " + name);
    }

    /**
     * The vanilla colors of a placed mob as one number, compared to repaint reused mobs
     * only when they change: a sheep's wool dye, a llama's carpet or a shulker's dye
     * (-1 = none) or a tropical fish's packed variant. {@code dyes} holds a fish's body and pattern dyes
     * as {@code body | pattern << 4}. Types with natural looks add the index of theirs,
     * {@code natural << 5 | dye + 1}; -1 means the first.
     */
    static int look(EntityType<?> type, int dye, int pattern, int dyes, int natural) {
        int look;
        if (type == EntityType.SHEEP) {
            look = Math.max(dye, DyeColor.WHITE.getId());
        } else if (type == EntityType.LLAMA || type == EntityType.SHULKER) {
            look = dye;
        } else if (type == EntityType.TROPICAL_FISH) {
            // A fish without a pattern keeps the variant a new fish has.
            look = pattern < 0 ? 0 : fishVariant(pattern, Math.max(dyes, 0) & 15, Math.max(dyes, 0) >> 4);
        } else {
            look = -1;
        }

        return naturals(type).isEmpty() ? look : Math.max(natural, 0) << 5 | look + 1;
    }

    /** Applies {@link #look}. */
    static void paint(MobEntity mob, int look) {
        List<String> naturals = naturals(mob.getType());
        if (!naturals.isEmpty()) {
            applyNatural(mob, naturals.get(look >> 5));
            look = (look & 31) - 1;
        }

        if (mob instanceof SheepEntity sheep) {
            sheep.setColor(DyeColor.byId(look));
        } else if (mob instanceof LlamaEntity llama) {
            llama.equipStack(
                EquipmentSlot.BODY,
                look < 0 ? ItemStack.EMPTY : new ItemStack(Registries.ITEM.get(Identifier.ofVanilla(DyeColor.byId(look).getName() + "_carpet")))
            );
        } else if (mob instanceof ShulkerEntity shulker) {
            shulker.setVariant(look < 0 ? Optional.empty() : Optional.of(DyeColor.byId(look)));
        } else if (mob instanceof TropicalFishEntity fish) {
            // The bucket tag sets only the variant, unlike a full NBT read.
            NbtCompound nbt = new NbtCompound();
            nbt.putInt(TropicalFishEntity.BUCKET_VARIANT_TAG_KEY, look);
            fish.copyDataFromNbt(nbt);
        }
    }

    /** Minecraft's packing of a tropical fish variant. */
    private static int fishVariant(int pattern, int body, int patternDye) {
        return pattern & 0xFFFF | body << 16 | patternDye << 24;
    }
}
